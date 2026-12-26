// Muse Glimmer 1.5 (arch "muse-glimmer") in g9-server, included by g9-server.cpp (after GenEngine, lookup_strip, ImgSpan).
//
// GlimmerEngine: one sequence (requests queue on its mutex), the dense 30B on one card or both (G9_TSPLIT=a,b: Glimmer
// fans every call out to rank 1 itself). A request shares the longest prefix the state still holds (prefix reuse, as
// InkEngine) and reads the rest in prefill chunks; images enter as embedding rows (prefill_embd). Glimmer's sliding-window
// layers keep only a window (a ring): a rewind below Glimmer::min_rewind() takes a checkpoint (ckpt.h) of the rings and of
// DFlash-2's instead, the longest whose tokens and images the request shares; the global layers' rows below it are the state's
// own. Checkpoints, in pinned host RAM (G9_CKPT_HOST_MB; G9_GL_CKPT_VRAM=n: n of them in VRAM, one card only; G9_GL_CKPT=0: none):
//   - at the end of every prompt of G9_GL_CKPT_MIN (512) tokens or more
//   - --sys-checkpoint: also where the system prompt and tools end (a new conversation with the same ones starts there)
//   - --edit-checkpoint: also 128 - 255 tokens before the prompt's end (an edited last message)
//   - --chat-resume MB: a conversation the state leaves goes to host RAM whole (ConvArchive, half of the budget a card), and a
//     request that goes on with it copies it back instead of reading it again
//
// Speculative decoding, lossless: every token is drawn from the target's own logits of the accepted prefix (greedy: the
// device argmax; sampled: the sampler on that row, its counter draw as a plain decode would make it) and a draft is kept
// only while it equals that token, so the reply is plain decoding's whatever the drafts. Drafts, in this order:
//   1. a long prompt lookup (LookupCtl::find_ix, 6+ tokens matched, up to G9_GL_LOOKUP_N = 23 drafts; past GlLookGate when
//      DFlash-2 could draft instead): over the state's own
//      tokens, then over lookup_strip's copy of the prompt without line numbers (G9_LOOKUP_STRIP; Claude Code Read -> Write);
//   2. else DFlash-2 (--dflash-file, or an --mtp-file whose architecture is "dflash"): up to --dflash-n-max (15) drafts from
//      the target's own hidden states (taps of layers 2/14/26/38/50, ingested after every pass);
//   3. else one plain step.
// G9_GL_SPEC: 0 plain decoding only, 1 lookup only, 2 lookup + DFlash-2 (default). G9_LOOKUP=0: no lookup.
// While DFlash-2 can draft, a lookup goes first only past GlLookGate (G9_GL_LK_GATE=0: always, as before): a match of
// G9_GL_LK_MIN (8) tokens or more, not inside a back-off after weak lookups, and faster by its measured rate. DFlash-2 alone
// keeps 5 - 15 tokens a pass on code and tool calls, so a weak 6-token coincidence that verifies 23 drafts to keep 1 costs
// more than it gains (an edit task: lookup 42 of 1012 drafts kept over 44 passes, DFlash-2 660 of 660).
// How many of DFlash-2's drafts a pass verifies: g9-draftlen.h (G9_GL_DRAFT_ADAPT, default 1; 0: all of them, as before).
// Stops on <|eot|> (200008) and <|end_of_text|> (200001), never on <|eom|> (200007): the turn goes on after a message.

#include "glimmer.h"
#include "glimmer_chat.h"
#include "glimmer_vision.h"
#include "../src/models/muse-glimmer/dflash2.h"
#include "g9-draftlen.h"
#include "hash/hash.h"
#include "stb/stb_image.h"
#include <list>
#include <unordered_map>

static bool glimmer_end(int32_t t) { return t == g9::glimmer::tok::kEot || t == g9::glimmer::tok::kEos; }

// lookup vs DFlash-2, per cycle in which both have drafts. It only picks drafts: the reply is plain decoding's either way.
//   - a match shorter than min_len (G9_GL_LK_MIN, 8) leaves the cycle to DFlash-2
//   - a lookup pass that keeps fewer than min(poor, its drafts) tokens (G9_GL_LK_POOR, 4) starts a back-off: the next 2, 4,
//     8 .. 64 offers go to DFlash-2 (doubling while the weak passes go on, reset by a good one); a reply starts afresh
//   - past those, LookupCtl's rate test: both are timed (tokens a ms, the pass's draft + verify) by match length, the faster
//     one goes, the other every 16th offer (kept for the process, as Qwen4's lookup vs MTP)
struct GlLookGate {
    bool on = true;
    int min_len = 8, poor = 4, cool = 0, streak = 0;
    long n_short = 0, n_cool = 0, n_rate = 0;
    LookupCtl ctl;   // arms [bucket][0 DFlash-2, 1 lookup]
    GlLookGate() {
        on = !getenv("G9_GL_LK_GATE") || atoi(getenv("G9_GL_LK_GATE")) != 0;
        if (const char * e = getenv("G9_GL_LK_MIN")) min_len = std::max(LookupCtl::MIN, atoi(e));
        if (const char * e = getenv("G9_GL_LK_POOR")) poor = std::max(1, atoi(e));
    }
    void begin() { cool = streak = 0; n_short = n_cool = n_rate = 0; }
    bool offer(int len) const { return on && len >= min_len; }   // an offer both arms are timed on
    // a lookup match of len tokens is on offer and DFlash-2 can draft: take the lookup?
    bool take(int len) {
        if (!on) return true;
        if (len < min_len) { ++n_short; return false; }
        if (cool > 0) { --cool; ++n_cool; return false; }
        if (!ctl.pick(LookupCtl::bucket(len))) { ++n_rate; return false; }
        return true;
    }
    // after the verify: lk the lookup's pass (nd drafts, a kept) or DFlash-2's on a lookup's offer of len; ms the pass
    void seen(int len, bool lk, int nd, int a, double ms) {
        if (!on || len < min_len) return;
        ctl.seen(LookupCtl::bucket(len), lk, a + 1, ms);
        if (!lk) return;
        if (a < std::min(poor, nd)) { streak = std::min(streak + 1, 6); cool = 1 << streak; }
        else streak = 0;
    }
};

class GlimmerEngine : public GenEngine {
public:
    GlimmerEngine(const std::string & path, int n_ctx, const std::string & dflash, int dfl_n_max) : n_ctx_(n_ctx) {
        tx = std::make_unique<Text>(path);
        f_.open(path);
        mc_ = load_config(f_);
        if (mc_.arch != Arch::GLIMMER) throw std::runtime_error("internal: GlimmerEngine on another architecture");
        GlimmerOptions o;
        o.n_ctx = n_ctx;
        if (const char * e = getenv("G9_PCHUNK")) o.prefill_chunk = std::max(Glimmer::NMAX + 1, atoi(e));
        m_ = std::make_unique<Glimmer>(f_, mc_.glim, o);
        dev_ = m_->home_device();
        G9_CK(hipSetDevice(dev_));
        if (!dflash.empty()) {
            DFlash2Target tg;
            tg.embed = DFlash2Target::embed_from(f_, f_.at("token_embd.weight"));
            Glimmer * g = m_.get();
            tg.lm_head = [g](const float * h, const void * hq8, int rows, float * lg, int64_t ld, hipStream_t st) { g->lm_head_raw(h, hq8, rows, lg, ld, st); };
            DFlash2Drafter::Opts op;
            op.n_max = std::max(1, std::min(dfl2::P, dfl_n_max));
            if (const char * e = getenv("G9_DFL_PMIN")) op.p_min = (float) atof(e);
            dft_ = std::make_unique<DFlash2Drafter>(dflash, m_->n_vocab(), tg, m_->stream(), op);
            if (!getenv("G9_DFL_GEMM") || atoi(getenv("G9_DFL_GEMM")) != 0) dft_->set_gemm(m_->gemm_ptr());   // the target's GEMM, same stream
            dctx_.ring.alloc(DFlash2Ctx::bytes());
            dctx_.reset();
            m_->set_tap_layers(std::vector<int>(dft_->taps(), dft_->taps() + dfl2::NTAP));
            m_->on_tap = [this](const float * rows, int n, int pos0) { if (!defer_tap_) dft_->ingest(dctx_, rows, n, pos0); };
            fprintf(stderr, "g9-server: Muse Glimmer: DFlash-2 drafter %s (%.2f GB, up to %d drafts a cycle, taps %d/%d/%d/%d/%d)\n",
                    dflash.c_str(), dft_->weight_bytes() / 1e9, op.n_max, dft_->taps()[0], dft_->taps()[1], dft_->taps()[2], dft_->taps()[3], dft_->taps()[4]);
        }
        init_ckpt();
        live_.n_ctx.store(n_ctx_, std::memory_order_relaxed);
        live_.speculative.store(dft_ != nullptr, std::memory_order_relaxed);
        live_.processing.store(false, std::memory_order_relaxed);
        live_.n_prompt_cache.store(0, std::memory_order_relaxed);
        warmup();
    }
    // G9_WARMUP (default 1): a dummy prompt of a chunk + 40 tokens, a verify pass and (DFlash-2) one draft, then reset
    void warmup() {
        if (getenv("G9_WARMUP") && atoi(getenv("G9_WARMUP")) == 0) return;
        const auto t0 = clk::now();
        Glimmer & m = *m_;
        const int n = std::min(m.pchunk() + 40, n_ctx_ - Glimmer::NMAX - 8);
        if (n < 2) return;
        std::vector<int32_t> w(n);
        for (int i = 0; i < n; ++i) w[i] = 1000 + (int32_t) ((int64_t) i * 7 % 997);
        m.reset();
        if (dft_) dctx_.reset();
        m.prefill(w.data(), n);
        int32_t id = 0;
        m.argmax_rows(1, &id);
        if (dft_) { int32_t d[dfl2::P]; dft_->draft(dctx_, id, m.n_past(), d); }
        m.forward_n(w.data(), 8);
        m.argmax_rows(8, w.data());
        m.commit(0);
        G9_CK(hipStreamSynchronize(m.stream()));
        m.reset();
        if (dft_) dctx_.reset();
        fprintf(stderr, "g9-server: warm-up %.2f s (--no-warmup skips)\n", std::chrono::duration<double>(clk::now() - t0).count());
    }
    int n_slots() const override { return 1; }
    int n_embd() const override { return mc_.glim.n_embd; }
    bool has_drafter() const { return dft_ != nullptr; }
    json slots_json(int id_offset = 0) const override {
        const bool proc = live_.processing.load(std::memory_order_acquire);
        const int pt = live_.n_prompt_tokens.load(std::memory_order_relaxed);
        const int pc = live_.n_prompt_cache.load(std::memory_order_relaxed);
        const int pp = live_.n_prompt_processed.load(std::memory_order_relaxed);
        const int nd = live_.n_decoded.load(std::memory_order_relaxed);
        const int mt = live_.max_tokens.load(std::memory_order_relaxed);
        const int rem = (proc && mt > 0) ? std::max(0, mt - nd) : -1;
        return json::array({json{
            {"id", id_offset},
            {"id_task", proc ? live_.id_task.load(std::memory_order_relaxed) : 0},
            {"n_ctx", live_.n_ctx.load(std::memory_order_relaxed)},
            {"speculative", live_.speculative.load(std::memory_order_relaxed)},
            {"is_processing", proc},
            {"n_prompt_tokens", proc ? pt : 0},
            {"n_prompt_tokens_cache", pc},
            {"n_prompt_tokens_processed", proc ? pp : 0},
            {"params", {{"n_predict", mt}}},
            {"next_token", json::array({json{{"n_decoded", proc ? nd : 0}, {"n_remain", rem}}})},
        }});
    }

    GenOut generate(const std::vector<int32_t> & T, const GenReq & r, const std::function<bool(const std::string &, bool)> & on_text) override {
        if (T.empty()) throw std::runtime_error("empty prompt");
        if ((int) T.size() + 8 > n_ctx_) throw std::runtime_error("prompt longer than the context (" + std::to_string(n_ctx_) + ")");
        const int E = mc_.glim.n_embd;
        for (auto & im : r.imgs) {   // image rows at sequential positions, inside the prompt, never its last token
            if (!im.seq || im.ny != 1 || !im.embd) throw std::runtime_error("internal: Glimmer takes sequential image rows only");
            if (im.at < 0 || im.at + im.nx >= (int) T.size()) throw std::runtime_error("internal: an image span outside the prompt");
            if ((int) im.embd->size() != im.nx * E) throw std::runtime_error("internal: image rows are not the decoder width");
            if (im.id.empty()) throw std::runtime_error("internal: an image span without its identity");
        }
        // the prompt without its line numbers (lookup drafts), outside the lock
        static const bool lk_on = !getenv("G9_LOOKUP") || atoi(getenv("G9_LOOKUP")) != 0;
        static const int spec_mode = getenv("G9_GL_SPEC") ? atoi(getenv("G9_GL_SPEC")) : 2;
        std::vector<int32_t> alt;
        if (spec_mode >= 1 && lk_on) alt = lookup_strip(*tx, T);

        std::lock_guard<std::mutex> lk(mu_);
        G9_CK(hipSetDevice(dev_));   // an HTTP thread
        Glimmer & m = *m_;
        GenOut out;
        const int N = (int) T.size();
        out.n_prompt = N;
        const auto t0 = clk::now();
        auto uncut = [&](size_t n) {   // a prefix that cuts an image span: back to its start (a span is reused whole)
            for (auto & im : r.imgs) if ((size_t) im.at < n && n < (size_t) (im.at + im.nx)) return (size_t) im.at;
            return n;
        };
        std::vector<ImgKey> req;
        for (auto & im : r.imgs) req.push_back({im.at, im.nx, im.id});
        // prefix reuse: the shared prefix (image spans by identity), at most N - 1 (the last token is read again for its logits)
        size_t L = 0;
        while (L < cur_.size() && L < T.size() && cur_[L] == T[L]) ++L;
        L = std::min(L, img_agree(cur_imgs_, req, L));
        L = std::min(L, (size_t) N - 1);
        if (!r.imgs.empty()) L = uncut(L);
        if (m.n_past() != (int) cur_.size()) L = 0;   // the state is not what cur_ says (an error before): start over
        if (arch_[0] && L < cur_.size()) archive(L);   // the rows past L are about to be rewritten
        const bool resumed = arch_[0] && r.imgs.empty() && resume(T, L);
        if (!resumed && (L != cur_.size() || m.n_past() != (int) cur_.size())) {
            int f = m.n_past() == (int) cur_.size() ? m.rewind_floor((int) L) : 0;
            if (f < (int) L) {
                const size_t want = L;
                const int base = m.swa_base(), lowest = m.min_rewind();
                const size_t c = restore(T, L, req);
                if (c > 0)
                    fprintf(stderr, "g9-server: Muse Glimmer: the shared prefix is %zu tokens, the sliding-window layers hold positions from %d (rewind >= %d): "
                                    "back at the checkpoint of %zu tokens\n", want, base, lowest, c);
                else {
                    fprintf(stderr, "g9-server: Muse Glimmer: the shared prefix is %zu tokens, but the sliding-window layers hold positions from %d "
                                    "only (rewind >= %d) and no checkpoint is shorter: the prompt is read again from the start\n", want, base, lowest);
                    m.reset();
                }
                f = (int) c;
            } else if (f == 0) m.reset();
            else m.set_n_past(f);
            L = (size_t) f;
            cur_.assign(T.begin(), T.begin() + L);
            if (dft_) DFlash2Drafter::trim(dctx_, (int) L);
        }
        // the rows past L are about to be rewritten: no checkpoint past it can come back (whatever G9_CKPT_DROP_PAST says, as
        // restore() counts on it)
        if (ck_) ck_->drop_after(L);
        if (dft_ && dctx_.hi > (int) L) DFlash2Drafter::trim(dctx_, (int) L);
        cur_imgs_.clear();
        for (auto & k : req) if ((size_t) k.at < L) cur_imgs_.push_back(k);
        out.n_reused = (int) L;
        out.enc_hits = r.enc_hits;
        for (auto & im : r.imgs) {
            out.img_rows += im.nx;
            out.img_rows_reused += std::max(0, std::min((int) L, im.at + im.nx) - im.at);
        }
        const int max_new = std::min(r.max_tokens, n_ctx_ - N - 8);
        live_.id_task.store(g_live_seq_.fetch_add(1, std::memory_order_relaxed) + 1, std::memory_order_relaxed);
        live_.n_prompt_tokens.store(N, std::memory_order_relaxed);
        live_.n_prompt_cache.store((int) L, std::memory_order_relaxed);
        live_.n_prompt_processed.store(0, std::memory_order_relaxed);
        live_.n_decoded.store(0, std::memory_order_relaxed);
        live_.max_tokens.store(max_new, std::memory_order_relaxed);
        live_.processing.store(true, std::memory_order_release);
        g_pf.begin(0, N - (int) L, (int) L);
        struct LiveGuard {
            LiveSlot & ls;
            const std::vector<int32_t> & cur;
            bool pf_open = true;
            ~LiveGuard() {
                if (pf_open) g_pf.end(0);
                ls.n_prompt_cache.store((int) cur.size(), std::memory_order_relaxed);
                ls.processing.store(false, std::memory_order_release);
            }
        } live_guard{live_, cur_, true};
        try {
            // T[a .. e) into the state, committed, in chunks; a chunk with image rows goes in as embedding rows.
            // Skip DFlash-2 tap copies & ingest for chunks that will leave the CAP-row ring before the prompt ends.
            struct TapGuard { Glimmer & m; bool & d; ~TapGuard() { m.set_tap_enabled(true); d = false; } } tap_guard{m, defer_tap_};
            std::vector<float> rows;
            auto feed = [&](int a, int e) {
                const int ch = m.pchunk();
                while (a < e) {
                    const int n = std::min(ch, e - a);
                    if (dft_) m.set_tap_enabled(a + n > e - dfl2::CAP);
                    bool img = false;
                    for (auto & im : r.imgs) if (im.at < a + n && a < im.at + im.nx) img = true;
                    if (img) {
                        rows.resize((size_t) n * E);
                        for (int t = a; t < a + n; ++t) {
                            float * dst = rows.data() + (size_t) (t - a) * E;
                            const ImgSpan * sp = nullptr;
                            for (auto & im : r.imgs) if (im.at <= t && t < im.at + im.nx) sp = &im;
                            if (sp) memcpy(dst, sp->embd->data() + (size_t) (t - sp->at) * E, (size_t) E * 4);
                            else if (T[t] >= 0) m.embed_host(&T[t], 1, dst);
                            else throw std::runtime_error("internal: a negative token id outside an image span");
                        }
                        m.prefill_embd(rows.data(), n);
                    } else m.prefill(&T[a], n);
                    cur_.insert(cur_.end(), T.begin() + a, T.begin() + a + n);
                    a += n;
                    live_.n_prompt_processed.store(std::max(0, a - (int) L), std::memory_order_relaxed);
                    g_pf.mark(0, a);
                    if (a < e && r.gone && r.gone->load(std::memory_order_relaxed)) throw ReadGone();
                }
            };
            if (ck_ && N - 1 >= ck_min_ && (int) L < N - 1) {   // the last token on its own, behind the checkpoint
                const int sys_cut = sys_checkpoint ? sys_end(T, r.sys_end) : 0;
                ck_->prefill(T, (int) L, m.stream(), feed, [&] { m.set_tap_enabled(true); put_bounds(); },
                             [&](size_t n) { return img_ident(req, n); }, sys_cut >= ck_min_ ? sys_cut : 0, edit_checkpoint);
                feed(N - 1, N);
            } else feed((int) L, N);
            m.set_tap_enabled(true);
            live_guard.pf_open = false;
            g_pf.end(0);
            cur_imgs_ = req;

            const int V = m.n_vocab();
            Sampler smp(r.sp, V);
            const bool lp = r.logprobs >= 0;
            const int tkK = !lp ? smp.topk_needed() : 0;   // 1: greedy, 2..64: GPU top-k, 0: full logits
            const bool greedy = tkK == 1;
            const int spec = lp ? 0 : spec_mode;
            std::vector<float> lg(tkK > 0 ? 0 : V);
            std::vector<int32_t> ki(tkK > 1 ? (size_t) Glimmer::NMAX * tkK : 0);
            std::vector<float> kv(tkK > 1 ? (size_t) Glimmer::NMAX * tkK : 0);
            std::vector<int32_t> in(Glimmer::NMAX), ids(Glimmer::NMAX);
            int32_t d[Glimmer::NMAX], lkd[Glimmer::NMAX];
            static const int lk_n = std::max(1, std::min(Glimmer::NMAX - 1, getenv("G9_GL_LOOKUP_N") ? atoi(getenv("G9_GL_LOOKUP_N")) : Glimmer::NMAX - 1));
            // the token row i of the last pass gives: full-logit fallback when tkK == 0
            auto draw = [&](int i) {
                if ((int) lg.size() < V) lg.resize(V);
                m.row_to_host(m.logits_n(i), lg.data());
                const int32_t y = smp.sample(lg.data());
                if (lp && !glimmer_end(y)) out.lps.push_back(token_logprob(lg.data(), V, y, r.logprobs));
                return y;
            };
            int32_t pend;
            if (greedy) m.argmax_rows(1, &pend);
            else if (tkK > 1) { m.topk_rows(m.logits_n(0), 1, tkK, ki.data(), kv.data()); pend = smp.sample_topk(ki.data(), kv.data(), tkK); }
            else pend = draw(0);
            smp.accept(pend);
            const auto t1 = clk::now();
            out.t_prompt = std::chrono::duration<double>(t1 - t0).count();
            size_t maxstop = 0;
            for (auto & x : r.stop) maxstop = std::max(maxstop, x.size());
            out.finish = "length";
            // one token's text: false when the reply ends here (a stop string, max_tokens, the client gone)
            auto emit = [&](int32_t y) {
                if (glimmer_end(y)) { out.finish = "stop"; return false; }
                out.text += tx->piece(y, true);   // <|start|>, <|message|>, <|eom|> are the parser's delimiters
                ++out.n_gen;
                live_.n_decoded.store(out.n_gen, std::memory_order_relaxed);
                for (auto & s : r.stop) {
                    if (s.empty()) continue;
                    const size_t from = out.text.size() > s.size() + 64 ? out.text.size() - s.size() - 64 : 0;
                    const size_t p = out.text.find(s, from);
                    if (p != std::string::npos) { out.text.resize(p); out.stop_word = s; out.finish = "stop"; return false; }
                }
                if (out.n_gen >= max_new) return false;
                const size_t safe = utf8_ok(out.text.substr(0, out.text.size() - std::min(out.text.size(), maxstop ? maxstop - 1 : 0)));
                if (!on_text(out.text.substr(0, safe), false)) { out.finish = "cancelled"; return false; }
                return true;
            };
            long n_lk = 0, n_dfl = 0, n_plain = 0, acc_lk = 0, acc_dfl = 0, dr_lk = 0, dr_dfl = 0, n_cut = 0, n_skip = 0;
            double dfl_ms = 0;
            // draft lengths (g9-draftlen.h): the DFlash-2 drafts a pass verifies, by what they are expected to give
            const bool adapt = adapt_ && dft_;
            g9draft::Calib & cal = cal_[greedy ? 0 : 1];
            g9draft::Rate rate;     // tokens a ms of this reply's recent cycles
            g9draft::Worth worth;   // whether DFlash-2's own pass pays
            float conf[dfl2::P];
            double Pk[dfl2::P];
            std::vector<int> take;
            bool warned = false;
            gate_.begin();
            while (emit(pend)) {
                const auto tc = clk::now();
                // drafts after pend, which is not in the state yet (it is the next pass's first column)
                const int room = std::min({Glimmer::NMAX - 1, max_new - out.n_gen, n_ctx_ - m.n_past() - 2});
                int nd = 0, src = 0;   // 1 lookup, 2 DFlash-2
                const bool dfl_ok = spec >= 2 && dft_ && room > 0 && dctx_.hi == m.n_past();
                int lk_len = 0, lk_c = 0;   // the lookup's match on offer this cycle (0: none) and its drafts (in lkd)
                if (spec >= 1 && room > 0 && lk_on) {
                    const int nh = (int) cur_.size() + 1;
                    auto h = [&](int i) { return i < nh - 1 ? cur_[i] : pend; };
                    int c = 0;
                    int len = LookupCtl::find(h, nh, d, std::min(room, lk_n), c);
                    if (len == 0 && !alt.empty()) len = LookupCtl::find_in(alt, h, nh, d, std::min(room, lk_n), c);
                    if (len > 0 && c > 0) {
                        lk_len = len;
                        if (!dfl_ok || gate_.take(len)) { nd = c; src = 1; }
                        else { lk_c = c; std::copy(d, d + c, lkd); }   // DFlash-2 goes first; these if it drafts nothing
                    }
                }
                double lam = 0, draft_ms = 0;
                int nd_all = 0;   // DFlash-2's drafts before the cut
                if (nd == 0 && spec >= 2 && dft_ && room > 0) {
                    if (dctx_.hi != m.n_past()) {
                        if (!warned) {
                            warned = true;
                            fprintf(stderr, "g9-server: Muse Glimmer: the drafter holds positions to %d, the state %d: no DFlash-2 drafts this reply\n", dctx_.hi, m.n_past());
                        }
                    } else if (adapt && !worth.draft()) ++n_skip;
                    else {
                        const auto ta = clk::now();
                        nd = std::min(room, dft_->draft(dctx_, pend, m.n_past(), d, conf));
                        draft_ms = std::chrono::duration<double, std::milli>(clk::now() - ta).count();
                        dfl_ms += draft_ms;
                        for (int k = 0; k < nd; ++k) if (d[k] < 0) { nd = k; break; }
                        src = nd > 0 ? 2 : 0;
                        if (adapt && nd > 0) {
                            nd_all = nd;
                            draft_ms_ += (draft_ms - draft_ms_) * (draft_ms_ > 0 ? 0.1 : 1.0);
                            const double col_ms = cost_.ctx_ms(m.n_past() * 1e-3);   // a column's own cost at this context
                            lam = rate.lambda(1.0 / (cost_.ms(1) + col_ms));
                            g9draft::chain(cal, conf, nd, Pk);
                            g9draft::pick({g9draft::Offer{Pk, nd, col_ms}}, 1, 1 + nd, cost_, lam, take);
                            if (take[0] < nd) ++n_cut;
                            nd = take[0];   // DFlash-2's cycle still, also when none of its drafts is worth a column
                        }
                    }
                }
                if (nd == 0 && lk_c > 0 && nd_all == 0) { nd = lk_c; src = 1; std::copy(lkd, lkd + lk_c, d); }
                for (int k = 0; k < nd; ++k) if (d[k] < 0) { nd = k; break; }   // never an image row's placeholder
                if (nd == 0 && nd_all == 0) src = 0;
                const auto tv = clk::now();
                in[0] = pend;
                for (int k = 0; k < nd; ++k) in[1 + k] = d[k];
                if (nd == 0) {
                    defer_tap_ = false;
                    m.decode(pend);
                } else {
                    defer_tap_ = true;   // ingest only the 1 + a accepted rows after verify
                    m.forward_n(in.data(), 1 + nd);
                }
                // verify: drafts 0 .. a - 1 equal the tokens drawn from the rows before them
                int a = 0;
                int32_t next;
                if (greedy) {
                    m.argmax_rows(1 + nd, ids.data());
                    while (a < nd && ids[a] == in[1 + a]) ++a;
                    next = ids[a];
                    for (int j = 0; j < a; ++j) smp.accept(in[1 + j]);
                    smp.accept(next);
                } else if (tkK > 1) {
                    m.topk_rows(m.logits_n(0), 1 + nd, tkK, ki.data(), kv.data());
                    for (int i = 0;; ++i) {
                        const int32_t y = smp.sample_topk(&ki[(size_t) i * tkK], &kv[(size_t) i * tkK], tkK);
                        smp.accept(y);
                        if (i < nd && y == in[1 + i] && !glimmer_end(y)) { ++a; continue; }
                        next = y;
                        break;
                    }
                } else {
                    for (int i = 0;; ++i) {
                        const int32_t y = draw(i);
                        smp.accept(y);
                        if (i < nd && y == in[1 + i] && !glimmer_end(y)) { ++a; continue; }
                        next = y;
                        break;
                    }
                }
                const double pass_ms = std::chrono::duration<double, std::milli>(clk::now() - tv).count();
                if (nd > 0) {
                    m.commit(1 + a);
                    defer_tap_ = false;
                    if (dft_) dft_->ingest(dctx_, m.tap_buffer(), 1 + a, m.tap_pos0());
                }
                cur_.insert(cur_.end(), in.begin(), in.begin() + 1 + a);
                if (dft_ && dctx_.hi > m.n_past()) DFlash2Drafter::trim(dctx_, m.n_past());
                const double cyc_ms = std::chrono::duration<double, std::milli>(clk::now() - tc).count();
                if (adapt) {
                    const double kt = (m.n_past() - 1 - a) * 1e-3;   // the context the pass's columns saw, thousands of tokens
                    if (tkK >= 1) cost_.seen(1 + nd, pass_ms, (1 + nd) * kt);   // not the full-logits readback's passes
                    rate.seen(1 + a, cyc_ms);
                    if (nd_all > 0) {
                        for (int k = 0; k < a; ++k) cal.seen(conf[k], true);
                        if (a < nd) cal.seen(conf[a], false);
                        worth.seen(a - lam * (cost_.ms(1 + nd) - cost_.ms(1) + cost_.ctx_ms(nd * kt)), lam * draft_ms_);
                    }
                }
                ++out.cycles; out.accepted += a;
                if (src == 1) { ++n_lk; dr_lk += nd; acc_lk += a; } else if (src == 2) { ++n_dfl; dr_dfl += nd; acc_dfl += a; } else ++n_plain;
                if (dfl_ok && lk_len > 0 && (src == 1 || src == 2)) gate_.seen(lk_len, src == 1, nd, a, cyc_ms);
                bool go = true;
                for (int j = 0; j < a && go; ++j) go = emit(in[1 + j]);
                if (!go) break;
                pend = next;
            }
            out.t_gen = std::chrono::duration<double>(clk::now() - t1).count();
            if (n_lk + n_dfl > 0)
                fprintf(stderr, "g9-server: Muse Glimmer drafts: lookup %ld cycles %ld/%ld kept, DFlash-2 %ld cycles %ld/%ld kept (%.2f ms a draft), "
                                "plain %ld; %.2f tokens a pass; lookups left to DFlash-2: %ld short, %ld backing off, %ld by rate\n",
                        n_lk, acc_lk, dr_lk, n_dfl, acc_dfl, dr_dfl, n_dfl ? dfl_ms / n_dfl : 0.0, n_plain,
                        out.cycles ? (double) (out.cycles + out.accepted) / out.cycles : 0.0, gate_.n_short, gate_.n_cool, gate_.n_rate);
            if (adapt && n_dfl + n_skip > 0)
                fprintf(stderr, "g9-server: Muse Glimmer draft lengths: %ld of %ld DFlash-2 cycles cut short, %ld passes without a draft; a pass %.1f ms + %.2f ms "
                                "a column + %.4f ms a column for every 1000 tokens of context, a draft %.1f ms, %.1f tokens a s\n",
                        n_cut, n_dfl, n_skip, cost_.a(), cost_.b(), cost_.k(), draft_ms_, 1e3 * rate.raw());
        } catch (const ReadGone &) {   // the client left while its prompt was read: what was read is kept
            if (m.n_past() != (int) cur_.size()) { reset_state(); }
            out.finish = "cancelled";
            out.t_prompt = std::chrono::duration<double>(clk::now() - t0).count();
            fprintf(stderr, "g9-server: the client left while its prompt was read: the %zu tokens read so far are kept\n", cur_.size());
        } catch (...) {
            reset_state();   // the state is unknown after an error: the next request starts over
            throw;
        }
        fprintf(stderr, "g9-server: prompt %d (%d reused) %.2f s, %d generated (%s), %.1f tok/s\n", out.n_prompt, out.n_reused, out.t_prompt,
                out.n_gen, out.finish.c_str(), out.t_gen > 0 ? out.n_gen / out.t_gen : 0.0);
        if (!r.imgs.empty())
            fprintf(stderr, "g9-server: images %zu, rows %d: encoder cache hits %d, decoder prefix reused %d of %d image rows (%d of %d tokens)\n",
                    r.imgs.size(), out.img_rows, out.enc_hits, out.img_rows_reused, out.img_rows, out.n_reused, out.n_prompt);
        on_text(out.text, true);
        return out;
    }

private:
    void reset_state() {
        try { m_->reset(); } catch (...) {}
        cur_.clear(); cur_imgs_.clear();
        if (dft_) dctx_.reset();
        if (ck_) ck_->clear();   // the global layers' rows may be anything
    }

    // ---- checkpoints: rank 0's rings, DFlash-2's ring, its bounds (a small buffer, so they travel with the bytes); then rank 1's
    void init_ckpt() {
        if (getenv("G9_GL_CKPT") && atoi(getenv("G9_GL_CKPT")) == 0) return;
        if (const char * e = getenv("G9_GL_CKPT_MIN")) ck_min_ = std::max(1, atoi(e));
        part_[0] = m_->state_regions(0);
        part_[1] = m_->state_regions(1);
        if (dft_) part_[0].push_back({dctx_.ring.p, dctx_.ring.n});
        G9_CK(hipSetDevice(dev_));
        bounds_.alloc(sizeof(DFlash2Ctx::Bounds));
        part_[0].push_back({bounds_.p, sizeof(DFlash2Ctx::Bounds)});
        std::vector<StateRegion> all = part_[0];
        all.insert(all.end(), part_[1].begin(), part_[1].end());
        size_t b[2] = {0, 0};
        for (int k = 0; k < 2; ++k) for (auto & x : part_[k]) b[k] += x.bytes;
        ck_ = std::make_unique<CheckpointStore>(all, getenv("G9_GL_CKPT_VRAM") ? std::max(0, atoi(getenv("G9_GL_CKPT_VRAM"))) : 0, ckpt_host_bytes());
        fprintf(stderr, "g9-server: Muse Glimmer: %.0f MB a checkpoint%s%s\n", (b[0] + b[1]) / 1048576.0,
                sys_checkpoint ? ", one where the system prompt ends" : "", edit_checkpoint ? ", one before the last message's end" : "");
        if (chat_resume_mb > 0) {
            const int ranks = part_[1].empty() ? 1 : 2;
            for (int k = 0; k < ranks; ++k) arch_[k] = std::make_unique<ConvArchive>((chat_resume_mb << 20) / ranks, b[k]);
            part_bytes_ = b[0];
            fprintf(stderr, "g9-server: Muse Glimmer: chat resume: up to %zu MB of host RAM\n", chat_resume_mb);
        }
    }
    hipStream_t part_stream(int k) const { return k ? m_->peer_stream() : m_->stream(); }
    void put_bounds() {   // before a copy of the state
        const DFlash2Ctx::Bounds b = dctx_.bounds();
        G9_CK(hipMemcpyWithStream(bounds_.p, &b, sizeof(b), hipMemcpyHostToDevice, m_->stream()));
    }
    void got_state(int n) {   // the regions hold the state at n tokens again
        DFlash2Ctx::Bounds b{};
        G9_CK(hipMemcpyWithStream(&b, bounds_.p, sizeof(b), hipMemcpyDeviceToHost, m_->stream()));
        m_->set_restored(n);
        if (dft_) dctx_.set_bounds(b);
    }
    // the longest checkpoint within T[0 .. L), its images the request's; its length (0: none, the state as it was)
    size_t restore(const std::vector<int32_t> & T, size_t L, const std::vector<ImgKey> & req) {
        if (!ck_ || L == 0) return 0;
        const size_t n = ck_->restore_longest(std::vector<int32_t>(T.begin(), T.begin() + L), m_->stream(),
                                              [&](const std::vector<int32_t> & p, const std::string & id) { return id == img_ident(req, p.size()); });
        if (n > 0) got_state((int) n);
        return n;
    }
    // --sys-checkpoint: the prompt's first message is the system prompt with the tools (glimmer_chat render): it ends where the second one starts
    static int sys_end(const std::vector<int32_t> & T, int given) {
        if (given > 0) return given;
        for (size_t i = 0, k = 0; i < T.size(); ++i) if (T[i] == g9::glimmer::tok::kStart && ++k == 2) return (int) i;
        return 0;
    }

    // ---- chat resume (as Engine::archive): the conversation the state holds, past `keep` tokens about to be rewritten. Its
    // checkpoints there and the state itself, with the global layers' rows; each card's part in its own archive
    void archive(size_t keep) {
        Glimmer & m = *m_;
        const size_t lim = cur_.size(), least = keep + (size_t) std::max(1, chat_resume_min);
        if (m.n_past() != (int) lim || lim < least) return;
        std::vector<ConvArchive::Point> pts[2];
        size_t n = 0;
        ck_->each_prefix_of(cur_, least - 1, lim, [&](size_t k, const void * p, bool host) {
            pts[0].push_back({k, p, host});
            pts[1].push_back({k, (const uint8_t *) p + part_bytes_, host});
            n = std::max(n, k);
        });
        if (n < lim) { put_bounds(); for (auto & p : pts) p.push_back({lim, nullptr, false}); n = lim; }
        if (std::any_of(cur_.begin(), cur_.begin() + n, [](int32_t t) { return t < 0; })) return;   // image rows
        const auto ta = clk::now();
        bool ok = true;
        for (int k = 0; k < 2 && ok; ++k)
            if (arch_[k]) ok = arch_[k]->put(cur_, m.seq_regions(k, (int) n), pts[k], part_stream(k), part_[k]);
        fprintf(stderr, "g9-server: Muse Glimmer: chat resume: %s %zu tokens (%zu states) in %.1f ms; %zu kept, %.0f MB\n", ok ? "kept" : "could not keep", n,
                pts[0].size(), std::chrono::duration<double, std::milli>(clk::now() - ta).count(), arch_[0]->entries(),
                (arch_[0]->bytes_used() + (arch_[1] ? arch_[1]->bytes_used() : 0)) / 1048576.0);
    }
    // a kept conversation that covers more of T than the L tokens (or the checkpoint below them) this state can give; L: what it then holds
    bool resume(const std::vector<int32_t> & T, size_t & L) {
        Glimmer & m = *m_;
        const bool here = m.n_past() == (int) cur_.size() && (L == cur_.size() || m.rewind_floor((int) L) == (int) L);
        const size_t have = here ? L : ck_->longest(std::vector<int32_t>(T.begin(), T.begin() + L));
        ConvArchive::Ref ref[2];
        size_t n = arch_[0]->find(T, T.size() - 1, ref[0]);
        while (n > 0 && arch_[1]) {   // the longest both cards have
            const size_t n1 = arch_[1]->find(T, n, ref[1]);
            if (n1 == n) break;
            n = n1 > 0 ? arch_[0]->find(T, n1, ref[0]) : 0;
        }
        if (n <= have) return false;
        const auto ta = clk::now();
        for (int k = 0; k < 2; ++k)
            if (arch_[k]) arch_[k]->load(ref[k], m.seq_regions(k, (int) n), part_[k], part_stream(k));
        got_state((int) n);
        cur_.assign(T.begin(), T.begin() + n);
        cur_imgs_.clear();
        ck_->clear();   // taken over the rows just replaced
        ck_->save(cur_, m.stream());
        L = n;
        fprintf(stderr, "g9-server: Muse Glimmer: chat resume: %zu tokens restored from host RAM in %.1f ms\n", n,
                std::chrono::duration<double, std::milli>(clk::now() - ta).count());
        return true;
    }
    GGUFFile f_;
    ModelConfig mc_;
    std::unique_ptr<Glimmer> m_;
    std::unique_ptr<DFlash2Drafter> dft_;
    DFlash2Ctx dctx_;
    std::vector<int32_t> cur_;      // the tokens the state holds
    std::vector<ImgKey> cur_imgs_;  // its image spans by identity
    GlLookGate gate_;               // lookup vs DFlash-2
    // draft lengths (g9-draftlen.h, G9_GL_DRAFT_ADAPT, default 1; 0: every draft the drafter gives is verified); kept for the process
    bool adapt_ = !getenv("G9_GL_DRAFT_ADAPT") || atoi(getenv("G9_GL_DRAFT_ADAPT")) != 0;
    g9draft::PassCost cost_;        // ms of a verify pass by its columns and context
    g9draft::Calib cal_[2];         // drafts kept by the drafter's confidence: greedy requests, sampled ones
    double draft_ms_ = 0;           // a DFlash-2 draft
    std::vector<StateRegion> part_[2];   // a checkpoint's regions, by card
    size_t part_bytes_ = 0;              // ... of card 0
    DevBuf bounds_;                      // DFlash2Ctx::Bounds, as a region
    int ck_min_ = 512;                   // G9_GL_CKPT_MIN
    std::unique_ptr<CheckpointStore> ck_;
    std::unique_ptr<ConvArchive> arch_[2];
    int n_ctx_, dev_ = 0;
    bool defer_tap_ = false;
    LiveSlot live_;
    std::mutex mu_;
};

// --mmproj with a Muse Glimmer projector (clip.vision.projector_type muse-glimmer-1.5): GlimmerVisionEncoder on the CPU, an
// encoder cache keyed by the image file's SHA-256 (G9_GL_VCACHE_MB, default 1024: Claude Code sends every image of a chat
// with every turn). Encoding is serialised (each call already uses every OpenMP thread).
struct GlimmerImages {
    std::unique_ptr<g9::GlimmerVisionEncoder> enc;
    std::mutex mu;
    struct Ent { std::shared_ptr<const std::vector<float>> rows; int n = 0; };
    std::list<std::string> lru;
    std::unordered_map<std::string, std::pair<Ent, std::list<std::string>::iterator>> cache;
    size_t held = 0, cap = (size_t) (getenv("G9_GL_VCACHE_MB") ? std::max(0, atoi(getenv("G9_GL_VCACHE_MB"))) : 1024) << 20;

    explicit GlimmerImages(const std::string & path) {
        g9::GlimmerVisionEncoder::Options o;
        if (const char * e = getenv("G9_GL_VTHREADS")) o.n_threads = atoi(e);
        if (const char * e = getenv("G9_GL_IMAGE_MAX_TOKENS")) o.max_tokens = std::max(16, std::min(4096, atoi(e)));
        enc = std::make_unique<g9::GlimmerVisionEncoder>(path, o);
        fprintf(stderr, "g9-server: Muse Glimmer vision: %s (%zu tensors, %.2f GB, CPU, at most %d rows an image)\n", path.c_str(),
                enc->n_tensors_bound(), enc->weight_bytes() / 1e9, o.max_tokens);
    }
    static bool is_glimmer(const std::string & mmproj) {
        const std::string t = g9::GlimmerVisionEncoder::probe_projector_type(mmproj);
        return t == "muse-glimmer-1.5" || t == "muse-glimmer";
    }
    // a content part (image_url / input_image / image, OpenAI or converted Anthropic) -> the file's bytes
    static std::string part_bytes(const json & part) {
        const std::string type = part.value("type", "");
        if (type == "video" || type == "video_url" || type == "input_video")
            throw std::invalid_argument("video input is not supported for Muse Glimmer yet (images only)");
        std::string url;
        auto from = [&](const json & v) {
            if (v.is_string()) url = v.get<std::string>();
            else if (v.is_object() && v.contains("url") && v["url"].is_string()) url = v["url"].get<std::string>();
        };
        if (part.contains("image_url")) from(part["image_url"]);
        else if (part.contains("image")) from(part["image"]);
        else if (part.contains("url")) from(part["url"]);
        if (url.empty() && part.contains("source") && part["source"].is_object() && part["source"].contains("data"))
            return b64_decode(part["source"]["data"].get<std::string>());
        const size_t comma = url.find(',');
        if (url.rfind("data:", 0) != 0 || comma == std::string::npos || url.substr(0, comma).find(";base64") == std::string::npos)
            throw std::invalid_argument("image_url: only base64 data: URLs are supported");
        return b64_decode(url.substr(comma + 1));
    }
    // the rows of an image file (cached), its SHA-256; hit: from the cache
    Ent rows(const std::string & file, std::string & id, bool & hit, double & ms) {
        id = hash_sha256_hex(file.data(), file.size());
        std::lock_guard<std::mutex> lk(mu);
        if (auto it = cache.find(id); it != cache.end()) {
            lru.splice(lru.begin(), lru, it->second.second);
            hit = true;
            return it->second.first;
        }
        hit = false;
        int w = 0, h = 0, ch = 0;
        unsigned char * px = stbi_load_from_memory((const unsigned char *) file.data(), (int) file.size(), &w, &h, &ch, 3);
        if (!px) throw std::invalid_argument(std::string("cannot decode an image: ") + (stbi_failure_reason() ? stbi_failure_reason() : "unknown format"));
        const auto t0 = clk::now();
        g9::GlimmerVisionOutput o;
        try { o = enc->encode_rgb(px, w, h); } catch (...) { stbi_image_free(px); throw; }
        stbi_image_free(px);
        ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
        Ent e;
        e.n = o.n_tokens;
        e.rows = std::make_shared<const std::vector<float>>(std::move(o.embd));
        fprintf(stderr, "g9-server: Muse Glimmer image %dx%d -> %dx%d px, %d rows (%dx%d), encoded in %.0f ms\n", w, h, o.in_w, o.in_h, o.n_tokens, o.nx, o.ny, ms);
        const size_t b = e.rows->size() * 4;
        if (cap > 0 && b <= cap) {
            lru.push_front(id);
            cache[id] = {e, lru.begin()};
            held += b;
            while (held > cap && !lru.empty()) {
                auto it = cache.find(lru.back());
                held -= it->second.first.rows->size() * 4;
                cache.erase(it);
                lru.pop_back();
            }
        }
        return e;
    }
};
