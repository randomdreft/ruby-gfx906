// Prompt reading as a pipeline of the two cards of a tensor split (G9_GL_PF_PIPE=<tokens>; included by glimmer.hip).
//
// A split prefill chunk crosses the cards twice a layer: each rank's partial of the attention output and of the FFN's
// down product goes to the other card and back (2 x n_embd floats a token a layer, through host memory without P2P), and
// that exchange is a third of the chunk's time. One card with both halves of a layer needs no exchange, so here card A
// runs layers [0, H) of a chunk in full while card B runs layers [H, n_layer) of the chunk before it, and only the
// residual (with its normed rows) crosses, once a chunk.
//
// The numbers are those of the split prefill, bit for bit: a stage is the same two half-width ranks, running the same
// kernels on the same halves of the weights (card A also holds rank 1's half of its layers, card B rank 0's half of its
// own: the "other half" objects below, which hold nothing else), and their partials are added in fp32 as k_gl_ts_sum
// adds them (mine + other, the same number on both sides). Only where the partials meet differs: a stage's two halves
// queue their kernels on one stream, each from its own host thread, and at a sum both threads wait until the other has
// queued its partial's kernels; then one kernel adds the two in place (no kernel waits on the card).
//
// K and V: a rank's cache holds its own heads of every layer, for decode on the split. A stage writes the rows of both
// ranks' heads on its card: the real rank's into its cache, the other half's into that object's own cache (one sequence,
// its layers only), from where the chunk's rows go to the other card's real rank after the stage. Before a read, that
// cache gets the sequence's earlier rows of those layers from the other card (a cached prefix).
//
// Between two chunks the last one has passed card A only. Its residual waits on card B, so the passes of other sequences
// run in between as usual; every call that reads or writes this sequence's state first lets card B finish (ts_run's
// touch, pipe_gate).
//
// Not through the pipeline (today's path): chunks whose rows the drafter taps, image rows, a call's last chunk when its
// logits are asked for (prefill; not prefill_more), fewer than 128 tokens, and prompts below G9_GL_PF_PIPE tokens.

// a[i] = b[i] = a[i] + b[i]: both halves' partials become the sum
__global__ void __launch_bounds__(256) k_gl_pipe_add(float4 * __restrict__ a, float4 * __restrict__ b, int n4) {
    const int i = (int) blockIdx.x * 256 + (int) threadIdx.x;
    if (i >= n4) return;
    const float4 x = a[i], y = b[i];
    const float4 s = make_float4(x.x + y.x, x.y + y.y, x.z + y.z, x.w + y.w);
    a[i] = s; b[i] = s;
}

// where the two halves of a stage meet: the second one to arrive queues the add
struct GlPipeSum {
    std::mutex m;
    std::condition_variable cv;
    float * x[2] = {};
    int here = 0;
    uint64_t gen = 0;
    bool fail = false;
    hipStream_t st = nullptr;
    void stop() { { std::lock_guard<std::mutex> l(m); fail = true; } cv.notify_all(); }
};

struct GlPipe {
    int H = 0;                               // card A runs layers [0, H), card B [H, n_layer)
    int dev[2] = {0, 0};
    GlPipeSum sum[2];                        // a card's two halves add their partials here
    std::unique_ptr<GlTsWorker> wk[2];       // the threads of sh[0], sh[1]
    std::unique_ptr<Glimmer> sh[2];          // card A: rank 1's half of layers [0, H); card B: rank 0's half of [H, n_layer)
    float * park[2] = {};                    // card B: the residual and its normed rows of the chunk between the stages
    float * hx = nullptr;                    // pinned: those rows on their way
    char * hkv[2] = {};                      // pinned: K and V rows on their way to the other card (one buffer a direction)
    size_t hkv_n = 0;
    bool busy = false;                       // a step is running: its own calls do not finish the pipeline again
    bool pend = false;                       // a chunk has passed card A only
    int pslot = 0, pp0 = 0, pnt = 0, pring = 0;
    int sh_slot = -1, sh_n = 0;              // sh[]'s caches hold rows [0, sh_n) of this sequence
    uint64_t steps = 0, alone = 0, tokens = 0;
    double t_stage = 0, t_move = 0;          // seconds in the stages; in the rows' way to the other card
    ~GlPipe() {
        int prev = 0;
        (void) hipGetDevice(&prev);
        for (int i = 0; i < 2; ++i) {
            if (!wk[i]) continue;
            GlPipe * p = this;
            wk[i]->post([p, i] { p->sh[i].reset(); (void) hipDeviceSynchronize(); });   // on its card
            (void) wk[i]->wait();
            wk[i].reset();
        }
        (void) hipSetDevice(dev[1]);
        for (float * p : park) if (p) (void) hipFree(p);
        (void) hipSetDevice(prev);
        if (hx) (void) hipHostFree(hx);
        for (char * p : hkv) if (p) (void) hipHostFree(p);
        if (steps) fprintf(stderr, "g9: glimmer pipeline: %llu tokens in %llu steps (%llu of them one card alone), %.2f s in the stages + %.2f s moving rows\n",
                           (unsigned long long) tokens, (unsigned long long) steps, (unsigned long long) alone, t_stage, t_move);
    }
};

void Glimmer::pipe_sum(float * x, size_t n) {
    GlPipeSum & S = *psum_;
    if (n % 4) throw std::runtime_error("glimmer: pipeline sum of " + std::to_string(n) + " floats");
    std::unique_lock<std::mutex> l(S.m);
    if (S.fail) throw std::runtime_error("glimmer: pipeline: the other half of the stage stopped");
    S.x[rank_] = x;
    if (++S.here == 2) {
        k_gl_pipe_add<<<(unsigned) ((n / 4 + 255) / 256), 256, 0, S.st>>>((float4 *) S.x[0], (float4 *) S.x[1], (int) (n / 4));
        S.here = 0; ++S.gen;
        l.unlock();
        S.cv.notify_all();
        return;
    }
    const uint64_t g = S.gen;
    S.cv.wait(l, [&] { return S.gen != g || S.fail; });
    if (S.gen == g) throw std::runtime_error("glimmer: pipeline: the other half of the stage stopped");
}

// what an other-half object leaves out: the lm head, the embedding and the matrices of the layers it does not run
bool Glimmer::pipe_skip(const TensorInfo & t) const {
    if (!part_ly_) return false;
    if (t.name == "output.weight" || t.name == "token_embd.weight") return true;
    int il = -1;
    return sscanf(t.name.c_str(), "blk.%d.", &il) == 1 && !has_layer(il) && glimmer_is_mat(t);
}

// the other halves, once, at the first long read (the cards hold everything else by then). False: today's path, for good
bool Glimmer::pipe_init() {
    if (pipe_) return true;
    if (pipe_off_ || pipe_min_ <= 0 || !ts_ || rank_ != 0) return false;
    pipe_off_ = true;
    const GlimmerConfig & c = c_;
    const int L = c.n_layer, H = L / 2, E = c.n_embd;
    Glimmer & r1 = *ts_->peer;
    const char * why = nullptr;
    if (comm_->dev[0] == comm_->dev[1]) why = "both halves are on one card";
    else if (L < 2) why = "one layer";
    else if (pm_ < 128) why = "the prefill chunk";
    else if (pf_f16_ && !Gemm::int8_path(M(0, "attn_q.weight")) && (int64_t) (c.n_head + c.n_head_kv) * HD <= c.n_ff && c.n_embd <= 2 * c.n_ff)
        why = "prefill chunks on the fused fp16 path";
    size_t need[2] = {0, 0}, fr[2] = {0, 0};
    if (!why) {   // room: an allocation that fails ends the process (out_of_vram), so ask first
        const size_t rowb = (size_t) kvrow_ * 4;   // K and V of a row
        for (int i = 0; i < 2; ++i) {
            const int lo = i == 0 ? 0 : H, hi = i == 0 ? H : L;
            const Glimmer & half = i == 0 ? r1 : *this;   // the rank whose half the card gets
            size_t kv = 0;
            for (int il = lo; il < hi; ++il) kv += (size_t) (c.is_swa[il] ? W_ : o_.n_ctx) * rowb;
            const size_t T = T_, F = c.n_ff, Hq = c.n_head, Hkv = c.n_head_kv;
            const size_t buf = T * (4 * (size_t) E + 3 * Hq * HD + 2 * Hkv * HD + 2 * F) * 4 + att_budget_ + ((size_t) 768 << 20);
            need[i] = half.w_.bytes() / (size_t) L * (size_t) (hi - lo) + kv + buf + (i == 1 ? 2 * T * E * 4 : 0);
            size_t tot = 0;
            G9_CK(hipSetDevice(comm_->dev[i]));
            G9_CK(hipMemGetInfo(&fr[i], &tot));
        }
        G9_CK(hipSetDevice(dev_));
        static const size_t keep = (size_t) std::max(0, env_int("G9_GL_PF_PIPE_KEEP_MB", 1024)) << 20;   // what stays free
        if (need[0] + keep > fr[0] || need[1] + keep > fr[1]) why = "no room";
    }
    if (why) {
        fprintf(stderr, "g9: glimmer G9_GL_PF_PIPE: off, prompts are read as before (%s", why);
        if (need[0]) fprintf(stderr, ": the cards need %.1f and %.1f GB, free %.1f and %.1f", need[0] / 1e9, need[1] / 1e9, fr[0] / 1e9, fr[1] / 1e9);
        fprintf(stderr, ")\n");
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    auto P = std::make_unique<GlPipe>();
    try {
        P->H = H; P->dev[0] = comm_->dev[0]; P->dev[1] = comm_->dev[1];
        P->sum[0].st = st_; P->sum[1].st = r1.st_;
        G9_CK(hipSetDevice(P->dev[1]));
        for (float *& p : P->park) G9_CK(hipMalloc((void **) &p, (size_t) T_ * E * 4));
        G9_CK(hipSetDevice(dev_));
        G9_CK(hipHostMalloc((void **) &P->hx, (size_t) 2 * T_ * E * 4, hipHostMallocDefault));
        P->hkv_n = (size_t) T_ * kvrow_ * 4 * (size_t) std::max(H, L - H);   // a chunk's rows of a stage's layers
        for (char *& p : P->hkv) G9_CK(hipHostMalloc((void **) &p, P->hkv_n, hipHostMallocDefault));
        GlimmerOptions so = o_;
        so.n_slots = 1; so.n_batch = 0;
        const GGUFFile & f = f_;
        const GlimmerConfig c0 = c0_;
        GlPipe * pp = P.get();
        for (int i = 0; i < 2; ++i) {
            P->wk[i] = std::make_unique<GlTsWorker>(P->dev[i]);
            const RankArg arg{comm_, i ^ 1, P->dev[i], i == 0 ? 0 : H, i == 0 ? H : L, i == 0 ? st_ : r1.st_};
            P->wk[i]->post([pp, i, &f, c0, so, arg] { pp->sh[i].reset(new Glimmer(f, c0, so, &arg)); });
        }
        std::exception_ptr e0 = P->wk[0]->wait(), e1 = P->wk[1]->wait();
        if (e0) std::rethrow_exception(e0);
        if (e1) std::rethrow_exception(e1);
    } catch (const std::exception & x) {
        P.reset();
        G9_CK(hipSetDevice(dev_));
        fprintf(stderr, "g9: glimmer G9_GL_PF_PIPE: off, prompts are read as before (%s)\n", x.what());
        return false;
    }
    G9_CK(hipSetDevice(dev_));
    size_t f1[2] = {0, 0};
    for (int i = 0; i < 2; ++i) {
        size_t tot = 0;
        G9_CK(hipSetDevice(P->dev[i]));
        G9_CK(hipMemGetInfo(&f1[i], &tot));
    }
    G9_CK(hipSetDevice(dev_));
    fprintf(stderr, "g9: glimmer G9_GL_PF_PIPE: prompts from %d tokens are read as a pipeline: card %d layers 0-%d, card %d layers %d-%d "
                    "(the other rank's half of them: %.2f and %.2f GB more, %.1f s)\n", pipe_min_, P->dev[0], H - 1, P->dev[1], H, L - 1,
            (fr[0] - f1[0]) / 1e9, (fr[1] - f1[1]) / 1e9, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    pipe_ = std::move(P);
    return true;
}

// a stage's input on card A: the chunk's embedding rows and layer 0's normed rows, as pass() makes them
void Glimmer::pipe_head(const int32_t * toks, int nt) {
    G9_CK(hipEventSynchronize(pin_ev_));
    embed_host(toks, nt, pin_);
    upload_rows(pin_, nt);
    launch_mix<0, false, false, false>(nt, c_.n_embd, t_.as<float>(), nullptr, nullptr, c_.eps, xres_[cur_].as<float>(),
        V(0, "attn_norm.weight"), c_.eps, xn_.p, nullptr, st_);
}

// layers [lo, hi) of a prefill chunk at p0 on this half; its partials meet the other half's at `sum`
void Glimmer::pipe_layers(GlPipeSum * sum, int lo, int hi, int nt, int p0, int ring) {
    struct Sum { GlPipeSum *& s; ~Sum() { s = nullptr; } } sw{psum_};
    psum_ = sum;
    try {
        gemm_->begin();
        ring_ = ring;
        for (int il = lo; il < hi; ++il) layer(il, nt, p0, true, false);
    } catch (...) { sum->stop(); throw; }
}

// the cache rows a chunk wrote in layers [lo, hi): from this object to the host (out), or from the host into `to`'s
void Glimmer::pipe_rows(Glimmer & to, int lo, int hi, int p0, int nt, int ring, char * host, bool out) {
    const size_t rb = (size_t) kvrow_ * 2;
    size_t o = 0;
    for (int il = lo; il < hi; ++il) {
        int row[2] = {p0, 0}, n[2] = {nt, 0};
        if (c_.is_swa[il]) {   // gl_row(p, ring, W_) of p0 .. p0 + nt - 1: the rows below the wrap sit at the ring's end
            if (p0 >= ring) row[0] = p0 - ring;
            else { row[0] = p0 - ring + W_; n[0] = ring - p0; row[1] = 0; n[1] = p0 + nt - ring; }
        }
        for (int s = 0; s < 2; ++s) {
            if (n[s] <= 0) continue;
            const size_t b = (size_t) n[s] * rb, at = (size_t) row[s] * rb;
            for (int kv = 0; kv < 2; ++kv) {
                const DevBuf & src = kv ? vc_[il] : kc_[il], & dst = kv ? to.vc_[il] : to.kc_[il];
                if (out) G9_CK(hipMemcpyAsync(host + o, (const char *) src.p + at, b, hipMemcpyDeviceToHost, st_));
                else     G9_CK(hipMemcpyAsync((char *) dst.p + at, host + o, b, hipMemcpyHostToDevice, to.st_));
                o += b;
            }
        }
    }
}

// rows [row, row + n) of layer il's K and V into `to`'s (the other card), through the host
void Glimmer::pipe_move(Glimmer & to, int il, int row, int n, char * host, size_t host_n) {
    const size_t rb = (size_t) kvrow_ * 2, step = std::max<size_t>(1, host_n / 2 / rb);
    for (size_t r = 0; r < (size_t) n; r += step) {
        const size_t m = std::min(step, (size_t) n - r), b = m * rb, at = ((size_t) row + r) * rb;
        G9_CK(hipMemcpyAsync(host, (const char *) kc_[il].p + at, b, hipMemcpyDeviceToHost, st_));
        G9_CK(hipMemcpyAsync(host + b, (const char *) vc_[il].p + at, b, hipMemcpyDeviceToHost, st_));
        G9_CK(hipStreamSynchronize(st_));
        G9_CK(hipMemcpyAsync((char *) to.kc_[il].p + at, host, b, hipMemcpyHostToDevice, to.st_));
        G9_CK(hipMemcpyAsync((char *) to.vc_[il].p + at, host + b, b, hipMemcpyHostToDevice, to.st_));
        G9_CK(hipStreamSynchronize(to.st_));
    }
}

// One step: card A takes the chunk toks[0, nt) through layers [0, H) while card B takes the chunk before it through the
// rest. toks null: card B alone (the pipeline's end). The current sequence is the one being read.
void Glimmer::pipe_step(const int32_t * toks, int nt) {
    GlPipe & P = *pipe_;
    Glimmer & r1 = *ts_->peer, & sa = *P.sh[0], & sb = *P.sh[1];
    const int L = c_.n_layer, H = P.H, E = c_.n_embd;
    const bool A = toks != nullptr, B = P.pend;
    if (!A && !B) return;
    G9_CK(hipSetDevice(dev_));
    struct Busy { bool & b; bool keep; ~Busy() { b = keep; } } busy{P.busy, P.busy};
    P.busy = true;
    int p0 = 0, ring = 0;
    if (A) {
        p0 = n_past_;
        if (nt < 1 || nt > T_ || nt > sa.T_) throw std::runtime_error("glimmer: pipeline chunk of " + std::to_string(nt) + " tokens");
        if (p0 + nt > o_.n_ctx) throw std::runtime_error("glimmer: context full (" + std::to_string(o_.n_ctx) + " tokens)");
        if (P.sh_slot != sel_ || P.sh_n != p0) {   // the sequence's earlier rows of the other halves' heads (B is false here)
            G9_CK(hipStreamSynchronize(st_));
            G9_CK(hipStreamSynchronize(r1.st_));
            if (B) throw std::runtime_error("glimmer: pipeline: a chunk waits while the other halves' rows are not the sequence's");
            if (p0 > 0)
                for (int il = 0; il < L; ++il) {
                    const int n = c_.is_swa[il] ? std::min(W_, o_.n_ctx > W_ ? W_ : p0) : p0;   // a ring: all of it
                    if (il < H) r1.pipe_move(sa, il, 0, n, P.hkv[0], P.hkv_n);
                    else pipe_move(sb, il, 0, n, P.hkv[1], P.hkv_n);
                }
            P.sh_slot = sel_; P.sh_n = p0;
        }
        ring = swa_ring_of(p0, nt, sbase_);
        r1.sbase_ = sbase_;
    }
    const auto t0 = std::chrono::steady_clock::now();
    std::exception_ptr ex[4];
    if (B) {
        const int bp0 = P.pp0, bnt = P.pnt, bring = P.pring;
        float * const px = P.park[0], * const pxn = P.park[1];
        GlPipeSum * const pc = &P.sum[1];
        auto stage = [=](Glimmer & g) {
            const size_t bytes = (size_t) bnt * E * 4;
            try {
                G9_CK(hipMemcpyAsync(g.xres_[g.cur_].p, px, bytes, hipMemcpyDeviceToDevice, g.st_));
                G9_CK(hipMemcpyAsync(g.xn_.p, pxn, bytes, hipMemcpyDeviceToDevice, g.st_));
            } catch (...) { pc->stop(); throw; }
            g.pipe_layers(pc, H, L, bnt, bp0, bring);
            G9_CK(hipStreamSynchronize(g.st_));
        };
        Glimmer * g1 = &r1, * g2 = &sb;
        ts_->worker->post([g1, stage] { stage(*g1); });
        P.wk[1]->post([g2, stage] { stage(*g2); });
    }
    if (A) {
        GlPipeSum * const pc = &P.sum[0];
        auto stage = [=](Glimmer & g) {
            try { g.pipe_head(toks, nt); } catch (...) { pc->stop(); throw; }
            g.pipe_layers(pc, 0, H, nt, p0, ring);
        };
        Glimmer * g2 = &sa;
        P.wk[0]->post([g2, stage] { stage(*g2); G9_CK(hipStreamSynchronize(g2->st_)); });
        try {
            stage(*this);
            const size_t bytes = (size_t) nt * E * 4;
            G9_CK(hipMemcpyAsync(P.hx, xres_[cur_].p, bytes, hipMemcpyDeviceToHost, st_));
            G9_CK(hipMemcpyAsync(P.hx + (size_t) nt * E, xn_.p, bytes, hipMemcpyDeviceToHost, st_));
            G9_CK(hipStreamSynchronize(st_));
        } catch (...) { ex[0] = std::current_exception(); }
        ex[1] = P.wk[0]->wait();
    }
    if (B) { ex[2] = ts_->worker->wait(); ex[3] = P.wk[1]->wait(); }
    G9_CK(hipSetDevice(dev_));
    for (auto & e : ex)
        if (e) {   // a half stopped in the middle of a chunk: the caches differ now
            try { std::rethrow_exception(e); } catch (const std::exception & x) { fprintf(stderr, "g9: glimmer pipeline: %s\n", x.what()); }
            abort();
        }
    const auto t1 = std::chrono::steady_clock::now();
    // the rows of the other halves' heads to the real ranks, the residual to card B
    if (B) sb.pipe_rows(*this, H, L, P.pp0, P.pnt, P.pring, P.hkv[1], true);
    if (A) sa.pipe_rows(r1, 0, H, p0, nt, ring, P.hkv[0], true);
    if (B) G9_CK(hipStreamSynchronize(sb.st_));
    if (A) G9_CK(hipStreamSynchronize(sa.st_));
    if (B) sb.pipe_rows(*this, H, L, P.pp0, P.pnt, P.pring, P.hkv[1], false);
    if (A) {
        sa.pipe_rows(r1, 0, H, p0, nt, ring, P.hkv[0], false);
        const size_t bytes = (size_t) nt * E * 4;
        G9_CK(hipMemcpyAsync(P.park[0], P.hx, bytes, hipMemcpyHostToDevice, r1.st_));
        G9_CK(hipMemcpyAsync(P.park[1], P.hx + (size_t) nt * E, bytes, hipMemcpyHostToDevice, r1.st_));
    }
    G9_CK(hipStreamSynchronize(st_));
    G9_CK(hipStreamSynchronize(r1.st_));
    P.t_stage += std::chrono::duration<double>(t1 - t0).count();
    P.t_move += std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
    ++P.steps;
    if (!A || !B) ++P.alone;
    if (A) {
        n_past_ += nt; r1.n_past_ += nt;
        last_n_ = 0; r1.last_n_ = 0;
        P.pend = true; P.pslot = sel_; P.pp0 = p0; P.pnt = nt; P.pring = ring;
        P.sh_n = p0 + nt;
        P.tokens += (uint64_t) nt;
    } else P.pend = false;
}

// card B finishes the chunk it owes (forget: the caller may change the sequence, so the other halves' rows are read again)
void Glimmer::pipe_flush(bool forget) {
    GlPipe & P = *pipe_;
    if (P.pend) {
        const int cur = sel_;
        if (P.pslot != cur) select(P.pslot);
        pipe_step(nullptr, 0);
        if (sel_ != cur) select(cur);
    }
    if (forget) P.sh_slot = -1;
}

// before a call that goes to both ranks (ts_run) or reads the caches: what it touches must be complete
void Glimmer::pipe_gate(int touch) {
    GlPipe & P = *pipe_;
    if (P.busy || touch == 0) return;
    if (!P.pend) P.sh_slot = -1;   // the call may change the rows the other halves hold copies of
    else if (touch > 0 || P.pslot == sel_) pipe_flush(true);
}

int Glimmer::pipe_in(const MultiSeg * segs, int nseg) const {
    if (!pipe_ || !pipe_->pend) return 0;
    for (int i = 0; i < nseg; ++i) if (segs[i].slot == pipe_->pslot) return 1;
    return 0;
}

// toks[0, n) of the current sequence through the pipeline, in chunks; returns how many it took (the rest: today's path).
// lazy: the last chunk too, its upper layers at the next call (prefill_more); else the call's last chunk is left
int Glimmer::pipe_feed(const int32_t * toks, int n, int more, bool lazy) {
    constexpr int MINC = 128;   // a shorter rest of a call is left to today's path
    if (pipe_min_ <= 0 || (pipe_off_ && !pipe_) || !ts_fan() || !toks) return 0;
    if (!pipe_ && !lazy && n > pm_) pipe_init();   // a server's warm-up: the load is not a first reader's wait
    const bool on = pipe_ && pipe_->pend && pipe_->pslot == sel_;   // the read goes on
    if (!on && n + more < pipe_min_) return 0;
    if (tap_on_ && !taps_.empty()) return 0;   // the drafter's rows come from one pass
    if (n < MINC || (!lazy && n <= pm_)) return 0;
    if (!pipe_init()) return 0;
    GlPipe & P = *pipe_;
    if (P.pend && P.pslot != sel_) pipe_flush(false);
    int d = 0;
    while (n - d >= MINC) {
        const int nt = std::min(pm_, n - d);
        if (!lazy && d + nt == n) break;
        pipe_step(toks + d, nt);
        d += nt;
    }
    return d;
}

void Glimmer::prefill_more(const int32_t * toks, int n, int more) {
    if (pipe_min_ > 0 && ts_fan()) {
        const int d = pipe_feed(toks, n, more, true);
        toks += d; n -= d;
    }
    if (n > 0) prefill(toks, n);
}
