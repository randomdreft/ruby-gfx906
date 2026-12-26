// Muse Glimmer 1.5 (arch "muse-glimmer") in g9-server, included by g9-server.cpp (after GenEngine, lookup_strip, ImgSpan).
//
// GlimmerEngine: the dense 30B on one card or both (G9_TSPLIT=a,b: Glimmer fans every call out to rank 1 itself), --slots N
// (1 .. 8) chats beside each other. Reading a prompt is time-sliced as described below; writing is batched (G9_GL_BATCH,
// default 1 with several slots: batch_loop() runs one pass for all slots that write, see there; 0: a turn a decode cycle).
// A slot is one chat: its tokens, checkpoints and drafter context on the host, its own KV cache of --ctx tokens
// (Glimmer::select) and DFlash-2 ring on the home card; the weights, the drafter's weights, the pass buffers and the
// chat-resume archive are shared. The GPU runs one pass at a time: a request,
// on its HTTP thread, takes a turn (g9-turn.h's TurnLock: in the order asked for, so no slot starves) for each prefill chunk
// and for each decode cycle (draft, verify pass, readback, commit, ingest), and lets go between them; text goes to the client
// outside the turns. So a long prompt holds the other chats up for one chunk at a time, and N chats decoding share the card's
// time about evenly. A chat's reply does not depend on the other slots: its passes read and write its own cache only, and the
// sampler is the request's.
// A request takes the idle slot whose chat it goes on with, else the least recently used idle one (choose(), G9_GL_SLOT_KEEP),
// and waits in line when all are busy (SlotGate; a client that leaves while waiting takes none). An error in a request
// resets its slot only. One slot: as before (a second request waits for the first).
// In a slot, a request shares the longest prefix the state still holds (prefix reuse, as
// InkEngine) and reads the rest in prefill chunks; images enter as embedding rows (prefill_embd). Glimmer's sliding-window
// layers keep only a window (a ring): a rewind below Glimmer::min_rewind() takes a checkpoint (ckpt.h) of the rings and of
// DFlash-2's instead, the longest whose tokens and images the request shares; the global layers' rows below it are the state's
// own. Checkpoints, a store a slot, in pinned host RAM (G9_CKPT_HOST_MB, shared out over the slots; G9_GL_CKPT_VRAM=n: n of
// them a slot in VRAM, one card only; G9_GL_CKPT=0: none):
//   - at the end of every prompt of G9_GL_CKPT_MIN (512) tokens or more
//   - --sys-checkpoint: also where the system prompt and tools end (a new conversation with the same ones starts there)
//   - --edit-checkpoint: also 128 - 255 tokens before the prompt's end (an edited last message)
//   - --chat-resume MB: a conversation a slot's state leaves goes to host RAM whole (ConvArchive, half of the budget a card;
//     one archive for all slots), and a request that goes on with it copies it back, into whichever slot it has, instead of
//     reading it again
//
// Speculative decoding, lossless: every token is drawn from the target's own logits of the accepted prefix (greedy: the
// device argmax; sampled: the sampler on that row, its counter draw as a plain decode would make it) and a draft is kept
// only while it equals that token, so the reply is plain decoding's whatever the drafts. Drafts, in this order:
//   1. a long prompt lookup (LookupCtl::find, 6+ tokens matched, up to G9_GL_LOOKUP_N = 23 drafts; past GlLookGate when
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
#include "g9-turn.h"
#include "g9-draftlen.h"
#include "hash/hash.h"
#include "stb/stb_image.h"
#include <list>
#include <optional>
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
    // a slot: one chat's state on the host. Its KV cache is Glimmer's sequence `id` (Glimmer::select), its drafter rings dctx's
    struct Slot {
        int id = 0;
        DFlash2Ctx dctx;
        std::vector<int32_t> cur;       // the tokens the state holds
        std::vector<ImgKey> cur_imgs;   // its image spans by identity
        GlLookGate gate;                // lookup vs DFlash-2
        g9draft::Rate rate;             // tokens a ms of its recent cycles (draft lengths)
        g9draft::Worth worth;           // whether DFlash-2's own pass pays
        // the chance that a lookup draft is kept given the ones before it (batched decode): kept drafts and first misses, fading
        double lk_kept = 19.0, lk_miss = 1.0;
        double lk_keep() const { return lk_kept / (lk_kept + lk_miss); }
        // the last DFlash-2 draft's lattice (batched decode, G9_GL_DRAFT_CARRY): row i scores the token at lat_pos + 1 + i
        dfl2::LatticeRow lat[dfl2::P];
        int lat_pos = -1;               // its anchor's position (-1: none)
        int32_t lat_next = -1;          // the token its walk expects after the last pass's (-1: the walk was left)
        std::vector<StateRegion> part[2];   // a checkpoint's regions, by card
        DevBuf bounds;                      // DFlash2Ctx::Bounds, as a region
        std::unique_ptr<CheckpointStore> ck;
        LiveSlot live;
        int np = 0, min_rw = 0;         // Glimmer's n_past() and min_rewind() when its last turn ended (choose() reads them)
    };
    // A turn: the GPU for one complete step of a slot's request (a prefill chunk; or a draft, the verify pass, its argmax / top-k
    // readback, commit and the drafter's ingest: they share the pass buffers, the logits and the taps). From the HTTP thread of
    // the request, in the order the turns were asked for (TurnLock). Inside it the slot's sequence is Glimmer's current one and the
    // tap callbacks feed the slot's drafter context; what a turn changes of the engine's own (taps off, a deferred ingest) is put
    // back when it ends, also by an exception. Nothing that can wait on a client runs in a turn.
    struct Turn {
        GlimmerEngine & e;
        Slot & S;
        Turn(GlimmerEngine & e_, Slot & S_) : e(e_), S(S_) {
            e.turn_.lock();
            try { e.m_->select(S.id); e.set_tap(true); }
            catch (...) { e.turn_.unlock(); throw; }
            e.defer_tap_ = false;
            e.act_ = &S;
        }
        ~Turn() {
            try { e.set_tap(true); } catch (...) {}   // the next turn's constructor tries again
            e.defer_tap_ = false;
            S.np = e.m_->n_past(); S.min_rw = e.m_->min_rewind();
            e.act_ = nullptr;
            e.turn_.unlock();
        }
        Turn(const Turn &) = delete;
        Turn & operator=(const Turn &) = delete;
    };

public:
    GlimmerEngine(const std::string & path, int n_ctx, const std::string & dflash, int dfl_n_max, int n_slots = 1) : n_ctx_(n_ctx), gate_(std::max(1, std::min(8, n_slots))) {
        tx = std::make_unique<Text>(path);
        f_.open(path);
        mc_ = load_config(f_);
        if (mc_.arch != Arch::GLIMMER) throw std::runtime_error("internal: GlimmerEngine on another architecture");
        GlimmerOptions o;
        o.n_ctx = n_ctx;
        o.n_slots = gate_.n();
        if (const char * e = getenv("G9_PCHUNK")) o.prefill_chunk = std::max(Glimmer::NMAX + 1, atoi(e));
        if (const char * e = getenv("G9_GL_SLOT_KEEP")) slot_keep_ = std::max(0, std::min(100, atoi(e)));
        // batched decode: on with several slots (G9_GL_BATCH=1: with one slot too, =0: the turns), columns a pass G9_GL_BATCH_COLS
        const int want_batch = getenv("G9_GL_BATCH") ? atoi(getenv("G9_GL_BATCH")) : (o.n_slots > 1 ? 1 : 0);
        if (want_batch) o.n_batch = std::max(Glimmer::NMAX, std::min(Glimmer::BMAX, getenv("G9_GL_BATCH_COLS") ? atoi(getenv("G9_GL_BATCH_COLS")) : Glimmer::BMAX));
        if (const char * e = getenv("G9_GL_DEC_SHARE")) share_ = std::max(0, std::min(100, atoi(e)));
        m_ = std::make_unique<Glimmer>(f_, mc_.glim, o);
        dev_ = m_->home_device();
        G9_CK(hipSetDevice(dev_));
        for (int s = 0; s < o.n_slots; ++s) { S_.push_back(std::make_unique<Slot>()); S_[s]->id = s; }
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
            m_->set_tap_layers(std::vector<int>(dft_->taps(), dft_->taps() + dfl2::NTAP));
            // the taps of a pass go to the drafter context of the slot whose turn it is (act_)
            m_->on_tap = [this](const float * rows, int n, int pos0) { if (!defer_tap_ && act_) dft_->ingest(act_->dctx, rows, n, pos0); };
            fprintf(stderr, "g9-server: Muse Glimmer: DFlash-2 drafter %s (%.2f GB, up to %d drafts a cycle, taps %d/%d/%d/%d/%d)\n",
                    dflash.c_str(), dft_->weight_bytes() / 1e9, op.n_max, dft_->taps()[0], dft_->taps()[1], dft_->taps()[2], dft_->taps()[3], dft_->taps()[4]);
        }
        init_ckpt();
        for (auto & S : S_) {
            S->live.n_ctx.store(n_ctx_, std::memory_order_relaxed);
            S->live.speculative.store(dft_ != nullptr, std::memory_order_relaxed);
            S->live.processing.store(false, std::memory_order_relaxed);
            S->live.n_prompt_cache.store(0, std::memory_order_relaxed);
        }
        if (S_.size() > 1)
            fprintf(stderr, "g9-server: Muse Glimmer: %zu slots, each a KV cache of %d tokens%s\n", S_.size(), n_ctx_, dft_ ? " and a drafter context" : "");
        warmup();
        if (want_batch) {
            if (m_->multi_exact()) {
                batch_ = true;
                bth_ = std::thread([this] { batch_loop(); });
                fprintf(stderr, "g9-server: Muse Glimmer: batched decode: the slots that write share each pass, up to %d columns (G9_GL_BATCH=0: turns)\n", m_->multi_max());
            } else
                fprintf(stderr, "g9-server: Muse Glimmer: no batched decode: G9_GL_W4 is not 1, so a pass's width would change a reply; the slots take turns\n");
        }
    }
    // G9_WARMUP (default 1): a dummy prompt of a chunk + 40 tokens, a verify pass and (DFlash-2) one draft, then reset. In slot 0
    void warmup() {
        if (getenv("G9_WARMUP") && atoi(getenv("G9_WARMUP")) == 0) return;
        const auto t0 = clk::now();
        Glimmer & m = *m_;
        const int n = std::min(m.pchunk() + 40, n_ctx_ - Glimmer::NMAX - 8);
        if (n < 2) return;
        std::vector<int32_t> w(n);
        for (int i = 0; i < n; ++i) w[i] = 1000 + (int32_t) ((int64_t) i * 7 % 997);
        Slot & S = *S_[0];
        struct Act { GlimmerEngine & e; ~Act() { e.act_ = nullptr; } } act{*this};
        m.select(0);
        act_ = &S;
        m.reset();
        if (dft_) S.dctx.reset();
        m.prefill(w.data(), n);
        int32_t id = 0;
        m.argmax_rows(1, &id);
        if (dft_) { int32_t d[dfl2::P]; dft_->draft(S.dctx, id, m.n_past(), d); }
        m.forward_n(w.data(), 8);
        m.argmax_rows(8, w.data());
        m.commit(0);
        if (m.multi_max() > Glimmer::NMAX) {   // batched decode: one pass of its kernels
            const int zero = 0;
            const Glimmer::MultiSeg sg{0, 8};
            m.forward_multi(&sg, 1, w.data());
            m.commit_multi(&zero);
        }
        G9_CK(hipStreamSynchronize(m.stream()));
        m.reset();
        if (dft_) S.dctx.reset();
        fprintf(stderr, "g9-server: warm-up %.2f s (--no-warmup skips)\n", std::chrono::duration<double>(clk::now() - t0).count());
    }
    int n_slots() const override { return (int) S_.size(); }
    int n_embd() const override { return mc_.glim.n_embd; }
    bool has_drafter() const { return dft_ != nullptr; }
    json slots_json(int id_offset = 0) const override {
        json out = json::array();
        for (int s = 0; s < (int) S_.size(); ++s) {
            const LiveSlot & live = S_[s]->live;
            const bool proc = live.processing.load(std::memory_order_acquire);
            const int pt = live.n_prompt_tokens.load(std::memory_order_relaxed);
            const int pc = live.n_prompt_cache.load(std::memory_order_relaxed);
            const int pp = live.n_prompt_processed.load(std::memory_order_relaxed);
            const int nd = live.n_decoded.load(std::memory_order_relaxed);
            const int mt = live.max_tokens.load(std::memory_order_relaxed);
            const int rem = (proc && mt > 0) ? std::max(0, mt - nd) : -1;
            out.push_back(json{
                {"id", id_offset + s},
                {"id_task", proc ? live.id_task.load(std::memory_order_relaxed) : 0},
                {"n_ctx", live.n_ctx.load(std::memory_order_relaxed)},
                {"speculative", live.speculative.load(std::memory_order_relaxed)},
                {"is_processing", proc},
                {"n_prompt_tokens", proc ? pt : 0},
                {"n_prompt_tokens_cache", pc},
                {"n_prompt_tokens_processed", proc ? pp : 0},
                {"params", {{"n_predict", mt}}},
                {"next_token", json::array({json{{"n_decoded", proc ? nd : 0}, {"n_remain", rem}}})},
            });
        }
        return out;
    }

    GenOut generate(const std::vector<int32_t> & T, const GenReq & r, const std::function<bool(const std::string &, bool)> & on_text) override {
        const auto t_in = clk::now();
        if (T.empty()) throw std::runtime_error("empty prompt");
        if ((int) T.size() + 8 > n_ctx_) throw std::runtime_error("prompt longer than the context (" + std::to_string(n_ctx_) + ")");
        const int E = mc_.glim.n_embd;
        for (auto & im : r.imgs) {   // image rows at sequential positions, inside the prompt, never its last token
            if (!im.seq || im.ny != 1 || !im.embd) throw std::runtime_error("internal: Glimmer takes sequential image rows only");
            if (im.at < 0 || im.at + im.nx >= (int) T.size()) throw std::runtime_error("internal: an image span outside the prompt");
            if ((int) im.embd->size() != im.nx * E) throw std::runtime_error("internal: image rows are not the decoder width");
            if (im.id.empty()) throw std::runtime_error("internal: an image span without its identity");
        }
        // the prompt without its line numbers (lookup drafts), before the request has a slot or a turn
        static const bool lk_on = !getenv("G9_LOOKUP") || atoi(getenv("G9_LOOKUP")) != 0;
        static const int spec_mode = getenv("G9_GL_SPEC") ? atoi(getenv("G9_GL_SPEC")) : 2;
        std::vector<int32_t> alt;
        if (spec_mode >= 1 && lk_on) alt = lookup_strip(*tx, T);
        std::vector<ImgKey> req;
        for (auto & im : r.imgs) req.push_back({im.at, im.nx, im.id});
        const int N = (int) T.size();

        // a slot: the request waits in line while all are busy, and takes none when its client leaves meanwhile
        const int si = gate_.acquire([&](const std::vector<bool> & busy, const std::vector<uint64_t> & used) { return choose(T, req, busy, used); },
                                     [&] { return r.gone && r.gone->load(std::memory_order_relaxed); });
        if (si < 0) {
            GenOut out;
            out.n_prompt = N;
            out.finish = "cancelled";
            fprintf(stderr, "g9-server: a waiting request was dropped: its client has left\n");
            on_text(out.text, true);
            return out;
        }
        struct Free { g9turn::SlotGate & g; int s; ~Free() { g.release(s); } } free_slot{gate_, si};   // last: after the turn and the gauges
        Slot & S = *S_[si];
        const std::string sl = S_.size() > 1 ? "slot " + std::to_string(si) + ": " : "";
        G9_CK(hipSetDevice(dev_));   // an HTTP thread
        Glimmer & m = *m_;           // the slot's sequence only inside a turn
        GenOut out;
        out.n_prompt = N;
        const auto t0 = clk::now();
        const char * mode = "plain";
        std::optional<Turn> turn;
        // prefix reuse: the shared prefix (image spans by identity), at most N - 1 (the last token is read again for its logits)
        size_t L = 0;
        try {
            turn.emplace(*this, S);
            L = shared(S, T, req);
            if (m.n_past() != (int) S.cur.size()) L = 0;   // the state is not what cur says (an error before): start over
            if (arch_[0] && L < S.cur.size()) archive(S, L);   // the rows past L are about to be rewritten
            const bool resumed = arch_[0] && r.imgs.empty() && resume(S, T, L);
            if (!resumed && (L != S.cur.size() || m.n_past() != (int) S.cur.size())) {
                int f = m.n_past() == (int) S.cur.size() ? m.rewind_floor((int) L) : 0;
                if (f < (int) L) {
                    const size_t want = L;
                    const int base = m.swa_base(), lowest = m.min_rewind();
                    const size_t c = restore(S, T, L, req);
                    if (c > 0)
                        fprintf(stderr, "g9-server: %sMuse Glimmer: the shared prefix is %zu tokens, the sliding-window layers hold positions from %d (rewind >= %d): "
                                        "back at the checkpoint of %zu tokens\n", sl.c_str(), want, base, lowest, c);
                    else {
                        fprintf(stderr, "g9-server: %sMuse Glimmer: the shared prefix is %zu tokens, but the sliding-window layers hold positions from %d "
                                        "only (rewind >= %d) and no checkpoint is shorter: the prompt is read again from the start\n", sl.c_str(), want, base, lowest);
                        m.reset();
                    }
                    f = (int) c;
                } else if (f == 0) m.reset();
                else m.set_n_past(f);
                L = (size_t) f;
                S.cur.assign(T.begin(), T.begin() + L);
                if (dft_) DFlash2Drafter::trim(S.dctx, (int) L);
            }
            // the rows past L are about to be rewritten: no checkpoint past it can come back (whatever G9_CKPT_DROP_PAST says, as
            // restore() counts on it)
            if (S.ck) S.ck->drop_after(L);
            if (dft_ && S.dctx.hi > (int) L) DFlash2Drafter::trim(S.dctx, (int) L);
            S.cur_imgs.clear();
            for (auto & k : req) if ((size_t) k.at < L) S.cur_imgs.push_back(k);
            turn.reset();
        } catch (...) {
            fail_slot(turn, S);   // the state is unknown after an error: the slot's next request starts over
            throw;
        }
        out.n_reused = (int) L;
        out.enc_hits = r.enc_hits;
        for (auto & im : r.imgs) {
            out.img_rows += im.nx;
            out.img_rows_reused += std::max(0, std::min((int) L, im.at + im.nx) - im.at);
        }
        const int max_new = std::min(r.max_tokens, n_ctx_ - N - 8);
        LiveSlot & live = S.live;
        live.id_task.store(g_live_seq_.fetch_add(1, std::memory_order_relaxed) + 1, std::memory_order_relaxed);
        live.n_prompt_tokens.store(N, std::memory_order_relaxed);
        live.n_prompt_cache.store((int) L, std::memory_order_relaxed);
        live.n_prompt_processed.store(0, std::memory_order_relaxed);
        live.n_decoded.store(0, std::memory_order_relaxed);
        live.max_tokens.store(max_new, std::memory_order_relaxed);
        live.processing.store(true, std::memory_order_release);
        g_pf.begin(si, N - (int) L, (int) L);
        struct LiveGuard {
            LiveSlot & ls;
            const std::vector<int32_t> & cur;
            int slot;
            bool pf_open = true;
            ~LiveGuard() {
                if (pf_open) g_pf.end(slot);
                ls.n_prompt_cache.store((int) cur.size(), std::memory_order_relaxed);
                ls.processing.store(false, std::memory_order_release);
            }
        } live_guard{live, S.cur, si, true};
        try {
            const int V = m.n_vocab();
            Sampler smp(r.sp, V);
            const bool lp = r.logprobs >= 0;
            const int tkK = !lp ? smp.topk_needed() : 0;   // 1: greedy, 2..64: GPU top-k, 0: full logits
            const bool greedy = tkK == 1;
            const int spec = lp ? 0 : spec_mode;
            mode = spec == 0 ? "plain" : greedy ? "greedy" : "sampled";
            std::vector<float> lg(tkK > 0 ? 0 : V);
            std::vector<int32_t> ki(tkK > 1 ? (size_t) Glimmer::NMAX * tkK : 0);
            std::vector<float> kv(tkK > 1 ? (size_t) Glimmer::NMAX * tkK : 0);
            std::vector<int32_t> in(Glimmer::NMAX), ids(Glimmer::NMAX);
            int32_t d[Glimmer::NMAX], lkd[Glimmer::NMAX];
            static const int lk_n = std::max(1, std::min(Glimmer::NMAX - 1, getenv("G9_GL_LOOKUP_N") ? atoi(getenv("G9_GL_LOOKUP_N")) : Glimmer::NMAX - 1));

            // T[a .. e) into the state, committed, in chunks, each chunk a turn of its own (the other slots' requests go between
            // them); a chunk with image rows goes in as embedding rows. The prompt's last chunk keeps its turn: its logits give the
            // first token. Skip DFlash-2 tap copies & ingest for chunks that will leave the CAP-row ring before the range ends.
            std::vector<float> rows;
            auto feed = [&](int a, int e) {
                const int ch = m.pchunk();
                while (a < e) {
                    const int n = std::min(ch, e - a);
                    bool img = false;
                    for (auto & im : r.imgs) if (im.at < a + n && a < im.at + im.nx) img = true;
                    if (img) {   // the rows on the host, before the turn
                        rows.resize((size_t) n * E);
                        for (int t = a; t < a + n; ++t) {
                            float * dst = rows.data() + (size_t) (t - a) * E;
                            const ImgSpan * sp = nullptr;
                            for (auto & im : r.imgs) if (im.at <= t && t < im.at + im.nx) sp = &im;
                            if (sp) memcpy(dst, sp->embd->data() + (size_t) (t - sp->at) * E, (size_t) E * 4);
                            else if (T[t] >= 0) m.embed_host(&T[t], 1, dst);
                            else throw std::runtime_error("internal: a negative token id outside an image span");
                        }
                    }
                    if (!turn) turn.emplace(*this, S);   // held already: behind a checkpoint's copy
                    if (dft_) set_tap(a + n > e - dfl2::CAP);
                    const auto tf = clk::now();
                    if (img) m.prefill_embd(rows.data(), n);
                    else if (a + n < N) m.prefill_more(&T[a], n, N - 1 - (a + n));   // no logits: a pipeline may read it (G9_GL_PF_PIPE)
                    else m.prefill(&T[a], n);
                    if (batch_) G9_CK(hipStreamSynchronize(m.stream()));   // the chunk's own time: the next pass is the decoders'
                    const double chunk_ms = std::chrono::duration<double, std::milli>(clk::now() - tf).count();
                    S.cur.insert(S.cur.end(), T.begin() + a, T.begin() + a + n);
                    a += n;
                    live.n_prompt_processed.store(std::max(0, a - (int) L), std::memory_order_relaxed);
                    g_pf.mark(si, a);
                    if (a < N) turn.reset();
                    if (batch_ && a < N - 1) share_wait(chunk_ms, r.gone.get());   // not before the prompt's last token
                    if (a < e && r.gone && r.gone->load(std::memory_order_relaxed)) throw ReadGone();
                }
            };
            if (S.ck && N - 1 >= ck_min_ && (int) L < N - 1) {   // the last token on its own, behind the checkpoint
                const int sys_cut = sys_checkpoint ? sys_end(T, r.sys_end) : 0;
                // a checkpoint's copy: in a turn (taken here, let go by the chunk behind it)
                S.ck->prefill(T, (int) L, m.stream(), feed, [&] { if (!turn) turn.emplace(*this, S); m.prefill_sync(); set_tap(true); put_bounds(S); },
                              [&](size_t n) { return img_ident(req, n); }, sys_cut >= ck_min_ ? sys_cut : 0, edit_checkpoint);
                feed(N - 1, N);
            } else {   // the last token on its own here too: its rows and logits are the same bits when the rest comes from the cache
                feed((int) L, N - 1);
                feed(N - 1, N);
            }
            if (!turn) throw std::runtime_error("internal: the prompt's last chunk left its turn");
            set_tap(true);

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
            turn.reset();
            smp.accept(pend);
            live_guard.pf_open = false;
            g_pf.end(si);
            S.cur_imgs = req;
            const auto t1 = clk::now();
            out.t_prompt = std::chrono::duration<double>(t1 - t0).count();
            size_t maxstop = 0;
            for (auto & x : r.stop) maxstop = std::max(maxstop, x.size());
            out.finish = "length";
            // one token's text: false when the reply ends here (a stop string, max_tokens, the client gone). Never in a turn:
            // on_text may wait for a slow client
            auto emit = [&](int32_t y) {
                if (glimmer_end(y)) { out.finish = "stop"; return false; }
                out.text += tx->piece(y, true);   // <|start|>, <|message|>, <|eom|> are the parser's delimiters
                ++out.n_gen;
                live.n_decoded.store(out.n_gen, std::memory_order_relaxed);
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
            float conf[dfl2::P];
            double Pk[dfl2::P];
            std::vector<int> take;
            S.rate = g9draft::Rate();
            S.worth.reset();
            bool warned = false;
            GlLookGate & gate = S.gate;
            gate.begin();
            if (batch_) {
                // batched decode (batch_loop): the loop feeds pend and the drafts of every decoding slot in one pass and hands
                // each slot its tokens; this thread only gives them to the client, in order, and says when it has enough
                Dec D;
                D.S = &S; D.smp = &smp; D.alt = &alt;
                D.greedy = greedy; D.tkK = tkK; D.lp = lp; D.spec = spec; D.logprobs = r.logprobs; D.max_new = max_new;
                D.sl = sl;
                S.lat_pos = -1;
                D.pend = pend;
                D.q.push_back(pend);
                D.fin = glimmer_end(pend) || ++D.n_out >= max_new;
                struct Leave {   // however this block ends, the loop lets go of D (and of the slot) before D dies
                    GlimmerEngine & e; Dec & d; bool in = false;
                    ~Leave() {
                        if (!in) return;
                        std::unique_lock<std::mutex> lk(e.bm_);
                        d.quit = true;
                        e.bcv_.notify_all();
                        d.cv.wait(lk, [&] { return d.left; });
                    }
                } leave{*this, D};
                if (!D.fin) {
                    std::lock_guard<std::mutex> lk(bm_);
                    if (bstop_) throw std::runtime_error("the engine is shutting down");   // the loop has ended: nobody would answer
                    dec_.push_back(&D);
                    leave.in = true;
                    bcv_.notify_all();
                }
                size_t got = 0, n_lp = 0;
                for (bool go = true; go;) {
                    std::vector<int32_t> ys;
                    bool fin;
                    {
                        std::unique_lock<std::mutex> lk(bm_);
                        D.cv.wait(lk, [&] { return D.q.size() > got || D.fin; });
                        ys.assign(D.q.begin() + got, D.q.end());
                        fin = D.fin;
                    }
                    for (int32_t y : ys) {
                        if (got > 0 && !glimmer_end(y)) ++n_lp;
                        ++got;
                        if (!emit(y)) { go = false; break; }
                    }
                    { std::lock_guard<std::mutex> lk(bm_); D.taken = got; }
                    bcv_.notify_all();   // room in its line again
                    if (fin && ys.empty()) break;   // an error in the loop
                }
                {
                    std::unique_lock<std::mutex> lk(bm_);
                    D.quit = true;
                    bcv_.notify_all();
                    D.cv.wait(lk, [&] { return D.left || !leave.in; });
                    leave.in = false;
                }
                if (D.err) std::rethrow_exception(D.err);
                if (lp) out.lps.insert(out.lps.end(), D.lps.begin(), D.lps.begin() + std::min(n_lp, D.lps.size()));
                out.cycles = D.cycles; out.accepted = D.accepted;
                n_lk = D.n_lk; n_dfl = D.n_dfl; n_plain = D.n_plain; acc_lk = D.acc_lk; acc_dfl = D.acc_dfl; dr_lk = D.dr_lk; dr_dfl = D.dr_dfl;
                n_cut = D.n_cut; n_skip = D.n_skip; dfl_ms = D.dfl_ms;
                if (D.n_car > 0)
                    fprintf(stderr, "g9-server: %sMuse Glimmer drafts: %ld passes with drafts from an earlier draft's lattice, %ld/%ld kept\n", sl.c_str(), D.n_car,
                            D.acc_car, D.dr_car);
            } else while (emit(pend)) {
                // a cycle, one turn: the drafts, the pass, its readback, commit and the drafter's ingest
                turn.emplace(*this, S);
                const auto tc = clk::now();   // the turn's own time: the gate's rates are not the other slots' waits
                // drafts after pend, which is not in the state yet (it is the next pass's first column)
                const int room = std::min({Glimmer::NMAX - 1, max_new - out.n_gen, n_ctx_ - m.n_past() - 2});
                int nd = 0, src = 0;   // 1 lookup, 2 DFlash-2
                const bool dfl_ok = spec >= 2 && dft_ && room > 0 && S.dctx.hi == m.n_past();
                int lk_len = 0, lk_c = 0;   // the lookup's match on offer this cycle (0: none) and its drafts (in lkd)
                if (spec >= 1 && room > 0 && lk_on) {
                    const int nh = (int) S.cur.size() + 1;
                    auto h = [&](int i) { return i < nh - 1 ? S.cur[i] : pend; };
                    int c = 0;
                    int len = LookupCtl::find(h, nh, d, std::min(room, lk_n), c);
                    if (len == 0 && !alt.empty()) len = LookupCtl::find_in(alt, h, nh, d, std::min(room, lk_n), c);
                    if (len > 0 && c > 0) {
                        lk_len = len;
                        if (!dfl_ok || gate.take(len)) { nd = c; src = 1; }
                        else { lk_c = c; std::copy(d, d + c, lkd); }   // DFlash-2 goes first; these if it drafts nothing
                    }
                }
                double lam = 0, draft_ms = 0;
                int nd_all = 0;   // DFlash-2's drafts before the cut
                if (nd == 0 && spec >= 2 && dft_ && room > 0) {
                    if (S.dctx.hi != m.n_past()) {
                        if (!warned) {
                            warned = true;
                            fprintf(stderr, "g9-server: %sMuse Glimmer: the drafter holds positions to %d, the state %d: no DFlash-2 drafts this reply\n", sl.c_str(),
                                    S.dctx.hi, m.n_past());
                        }
                    } else if (adapt && !S.worth.draft()) ++n_skip;
                    else {
                        const auto ta = clk::now();
                        nd = std::min(room, dft_->draft(S.dctx, pend, m.n_past(), d, conf));
                        draft_ms = std::chrono::duration<double, std::milli>(clk::now() - ta).count();
                        dfl_ms += draft_ms;
                        for (int k = 0; k < nd; ++k) if (d[k] < 0) { nd = k; break; }
                        src = nd > 0 ? 2 : 0;
                        if (adapt) {
                            nd_all = nd;
                            draft_ms_ += (draft_ms - draft_ms_) * (draft_ms_ > 0 ? 0.1 : 1.0);
                            lam = S.rate.lambda(1.0 / (cost_.ms(1) + cost_.ctx_ms(m.n_past() * 1e-3)));
                            g9draft::chain(cal, conf, nd, Pk);
                            g9draft::pick({g9draft::Offer{Pk, nd, cost_.ctx_ms(m.n_past() * 1e-3)}}, 1, 1 + nd, cost_, lam, take);
                            if (take[0] < nd) ++n_cut;
                            nd = take[0];
                            src = 2;   // DFlash-2's cycle, also when none of its drafts is worth a column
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
                    if (dft_) dft_->ingest(S.dctx, m.tap_buffer(), 1 + a, m.tap_pos0());
                }
                S.cur.insert(S.cur.end(), in.begin(), in.begin() + 1 + a);
                if (dft_ && S.dctx.hi > m.n_past()) DFlash2Drafter::trim(S.dctx, m.n_past());
                const double cyc_ms = std::chrono::duration<double, std::milli>(clk::now() - tc).count();
                if (adapt_) {   // in the turn: cost_ and cal_ are the engine's
                    const double kt = (m.n_past() - 1 - a) * 1e-3;   // the context the pass's columns saw, thousands of tokens
                    if (tkK >= 1) cost_.seen(1 + nd, pass_ms, (1 + nd) * kt);   // not the full-logits readback's passes
                    S.rate.seen(1 + a, cyc_ms);
                    if (nd_all > 0) {
                        for (int k = 0; k < a; ++k) cal.seen(conf[k], true);
                        if (a < nd) cal.seen(conf[a], false);
                        S.worth.seen(a - lam * (cost_.ms(1 + nd) - cost_.ms(1) + cost_.ctx_ms(nd * kt)), lam * draft_ms_);
                    }
                }
                turn.reset();
                ++out.cycles; out.accepted += a;
                if (src == 1) { ++n_lk; dr_lk += nd; acc_lk += a; } else if (src == 2) { ++n_dfl; dr_dfl += nd; acc_dfl += a; } else ++n_plain;
                if (dfl_ok && lk_len > 0 && (src == 1 || src == 2)) gate.seen(lk_len, src == 1, nd, a, cyc_ms);
                bool go = true;
                for (int j = 0; j < a && go; ++j) go = emit(in[1 + j]);
                if (!go) break;
                pend = next;
            }
            out.t_gen = std::chrono::duration<double>(clk::now() - t1).count();
            if (n_lk + n_dfl > 0)
                fprintf(stderr, "g9-server: %sMuse Glimmer drafts: lookup %ld cycles %ld/%ld kept, DFlash-2 %ld cycles %ld/%ld kept (%.2f ms a draft), "
                                "plain %ld; %.2f tokens a pass; lookups left to DFlash-2: %ld short, %ld backing off, %ld by rate\n", sl.c_str(),
                        n_lk, acc_lk, dr_lk, n_dfl, acc_dfl, dr_dfl, n_dfl ? dfl_ms / n_dfl : 0.0, n_plain,
                        out.cycles ? (double) (out.cycles + out.accepted) / out.cycles : 0.0, gate.n_short, gate.n_cool, gate.n_rate);
            if (adapt && n_dfl + n_skip > 0)
                fprintf(stderr, "g9-server: %sMuse Glimmer draft lengths: %ld of %ld DFlash-2 cycles cut short, %ld passes without a draft; a pass %.1f ms + %.2f ms a column "
                                "+ %.4f ms a column for every 1000 tokens of context, a draft %.1f ms, %.1f tokens a s\n", sl.c_str(), n_cut, n_dfl, n_skip, cost_.a(), cost_.b(), cost_.k(), draft_ms_, 1e3 * (batch_ ? brate_.raw() : S.rate.raw()));
        } catch (const ReadGone &) {   // the client left while its prompt was read (between two turns): what was read is kept
            bool ok = false;
            try { if (!turn) turn.emplace(*this, S); m.prefill_sync(); ok = m.n_past() == (int) S.cur.size(); } catch (...) {}   // no chunk of it is still on its way
            if (ok) turn.reset(); else fail_slot(turn, S);
            out.finish = "cancelled";
            out.t_prompt = std::chrono::duration<double>(clk::now() - t0).count();
            fprintf(stderr, "g9-server: %sthe client left while its prompt was read: the %zu tokens read so far are kept\n", sl.c_str(), S.cur.size());
        } catch (...) {
            fail_slot(turn, S);   // the state is unknown after an error: the slot's next request starts over (the other slots go on)
            throw;
        }
        // the line of every engine with slots (Engine::finish): waited = for a slot; read and wrote hold the turns of the other slots
        fprintf(stderr, "g9-server: slot %d: waited %.2f s, read %.2f s, wrote %.2f s: prompt %d (%d reused), %d generated (%s), %.1f tok/s, %s",
                si, std::chrono::duration<double>(t0 - t_in).count(), out.t_prompt, out.t_gen, out.n_prompt, out.n_reused, out.n_gen, out.finish.c_str(),
                out.t_gen > 0 ? out.n_gen / out.t_gen : 0.0, mode);
        if (out.cycles) fprintf(stderr, ", %d cycles (%.2f drafts accepted a cycle)", out.cycles, (double) out.accepted / out.cycles);
        fprintf(stderr, "\n");
        if (!r.imgs.empty())
            fprintf(stderr, "g9-server: %simages %zu, rows %d: encoder cache hits %d, decoder prefix reused %d of %d image rows (%d of %d tokens)\n", sl.c_str(),
                    r.imgs.size(), out.img_rows, out.enc_hits, out.img_rows_reused, out.img_rows, out.n_reused, out.n_prompt);
        on_text(out.text, true);
        return out;
    }

    ~GlimmerEngine() override {
        { std::lock_guard<std::mutex> lk(bm_); bstop_ = true; }
        bcv_.notify_all();
        if (bth_.joinable()) bth_.join();
    }

private:
    // ---- batched decode (G9_GL_BATCH, default 1 with --slots > 1): one loop thread runs the decode passes of every slot that is
    // writing, all of them in each pass (Glimmer::forward_multi: [pending token, drafts] of each slot side by side, the weights
    // read once), instead of a turn a slot. A pass is one turn (TurnLock), so the prompt chunks and state changes of the
    // requests' own threads go between two passes; a request that reads a long prompt waits after each chunk until the
    // decoders have had their share of the GPU (share_wait). A slot's reply is what it would be alone: its columns read
    // and write its own cache (forward_multi), its tokens are drawn from its own rows by its own sampler.
    struct Dec {
        Slot * S = nullptr;
        Sampler * smp = nullptr;
        const std::vector<int32_t> * alt = nullptr;
        bool greedy = false, lp = false;
        int tkK = 0, spec = 0, logprobs = -1, max_new = 0;
        std::string sl;
        int32_t pend = 0;                 // the token the next pass feeds
        int n_out = 0;                    // tokens handed over that count as generated
        // shared with the request's thread, under bm_
        std::vector<int32_t> q;           // the reply's tokens, in order
        size_t taken = 0;                 // of them, given to the client
        bool fin = false, quit = false, left = false;
        std::condition_variable cv;
        std::exception_ptr err;
        std::vector<TokLogprob> lps;      // logprobs: of q's tokens past the first that are not an end token
        // the loop's own
        bool warned = false;
        long n_lk = 0, n_dfl = 0, n_plain = 0, acc_lk = 0, acc_dfl = 0, dr_lk = 0, dr_dfl = 0, n_cut = 0, n_skip = 0;
        long n_car = 0, acc_car = 0, dr_car = 0;   // passes whose drafts came from an earlier draft's lattice
        int cycles = 0, accepted = 0;
        double dfl_ms = 0;
    };
    // one slot's part of a pass
    struct Part {
        Dec * d = nullptr;
        int np = 0, col0 = 0, nd = 0, nd_all = 0, src = 0, lk_len = 0, lk_c = 0, a = 0;   // src: 1 lookup, 2 DFlash-2, 3 its lattice again
        int kind = 0;                     // the drafts' calibration: 0 a new draft, 1 the same walk continued, 2 a walk from another token
        int32_t d_next = -1;              // the walk's pick after the drafts in the pass (-1: none)
        bool dfl_ok = false, lookup_offer = false;
        int32_t in[Glimmer::NMAX], lkd[Glimmer::NMAX];
        float conf[dfl2::P];
        double P[Glimmer::NMAX];
        double draft_ms = 0;
    };
    // a prompt chunk of chunk_ms was just read: wait until the decoding slots have had share_ % of that time since (or none decodes)
    void share_wait(double chunk_ms, const std::atomic<bool> * gone) {
        if (share_ <= 0 || share_ >= 100) return;
        std::unique_lock<std::mutex> lk(bm_);
        const double until = dec_ms_ + chunk_ms * share_ / (100 - share_);
        while (!bstop_ && dec_ready_ > 0 && dec_ms_ < until && !(gone && gone->load(std::memory_order_relaxed)))
            scv_.wait_for(lk, std::chrono::milliseconds(20));
    }
    // under bm_: slots that have left go; true when one is ready for a pass
    bool sweep() {
        int ready = 0;
        for (size_t i = 0; i < dec_.size();) {
            Dec & d = *dec_[i];
            if (d.quit || d.fin) {
                d.left = true;
                d.cv.notify_all();
                dec_.erase(dec_.begin() + i);
                continue;
            }
            if (d.q.size() - d.taken < (size_t) backlog_) ++ready;
            ++i;
        }
        dec_ready_ = ready;
        if (!ready) scv_.notify_all();
        return ready > 0;
    }
    void batch_loop() {
        G9_CK(hipSetDevice(dev_));
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(bm_);
                bcv_.wait(lk, [&] { return bstop_ || sweep(); });
                if (bstop_) { for (Dec * d : dec_) { d->fin = d->left = true; d->cv.notify_all(); } dec_.clear(); return; }
            }
            turn_.lock();
            std::vector<Dec *> A;
            try {
                set_tap(true);
                defer_tap_ = false;
                act_ = nullptr;
                batch_pass(A);
            } catch (...) {   // the state of every slot in the pass is unknown: each of their requests ends with the error and resets its slot
                std::lock_guard<std::mutex> lk(bm_);
                if (A.empty()) A = dec_;   // before the pass had its slots (the taps): every writer, or the loop would spin on the same error
                for (Dec * d : A) { d->err = std::current_exception(); d->fin = true; d->cv.notify_all(); }
            }
            turn_.unlock();
        }
    }
    // DFlash-2 drafts from the slot's last lattice, for the pending token pend at position np: the walk from pend's row on, when
    // pend is one of that row's candidates (the selector scores each row's candidates given the one before, so the rows after
    // pend follow from it without another drafter pass). kind: 1 the same walk as the draft's own (pend is what it picked,
    // and so were all tokens before it), 2 a walk from another candidate. Returns the drafts (0: none).
    static int lat_walk(const Slot & S, int32_t pend, int np, int32_t * out, float * conf, int & kind) {
        const int r = np - S.lat_pos - 1;   // pend's row
        if (S.lat_pos < 0 || r < 0 || r >= dfl2::P - 1) return 0;
        int pred = -1;
        for (int c = 0; c < dfl2::TOP; ++c) if (S.lat[r].id[c] == pend) { pred = c; break; }
        if (pred < 0) return 0;
        kind = S.lat_next == pend ? 1 : 2;
        int k = 0;
        for (int i = r + 1; i < dfl2::P; ++i, ++k) {
            const float * sc = S.lat[i].s[pred];
            int b = 0;
            for (int c = 1; c < dfl2::TOP; ++c) if (sc[c] > sc[b]) b = c;
            float sum = 0.0f;
            for (int c = 0; c < dfl2::TOP; ++c) sum += std::exp(sc[c] - sc[b]);
            pred = b;
            out[k] = S.lat[i].id[b];
            conf[k] = 1.0f / sum;
        }
        return k;
    }
    // hand y to d's request: false when the reply ends with it (as emit() in generate decides: an end token, max_tokens)
    static bool hand(Dec & d, int32_t y) {
        d.q.push_back(y);
        if (glimmer_end(y)) { d.fin = true; return false; }
        if (++d.n_out >= d.max_new) { d.fin = true; return false; }
        return true;
    }
    // One pass for every ready slot, in a turn: drafts (lookup or DFlash-2, a slot at a time), which of them the pass verifies
    // (g9-draftlen.h: by their expected gain over all slots), forward_multi, readback, and for each slot what the turn loop does:
    // verify with its own sampler, commit, ingest its tap rows, hand its tokens over.
    void batch_pass(std::vector<Dec *> & A) {
        Glimmer & m = *m_;
        static const bool lk_on = !getenv("G9_LOOKUP") || atoi(getenv("G9_LOOKUP")) != 0;
        static const int lk_n = std::max(1, std::min(Glimmer::NMAX - 1, getenv("G9_GL_LOOKUP_N") ? atoi(getenv("G9_GL_LOOKUP_N")) : Glimmer::NMAX - 1));
        {
            std::lock_guard<std::mutex> lk(bm_);
            for (Dec * d : dec_) {
                if (d->quit || d->fin || d->q.size() - d->taken >= (size_t) backlog_ || (int) A.size() >= m.multi_max()) continue;
                // what is wrong with one slot alone ends that slot's request only (nothing of it has run): the others write on
                const int np = m.n_past_of(d->S->id);
                if (np != (int) d->S->cur.size() || np + 1 > n_ctx_) {
                    d->err = std::make_exception_ptr(std::runtime_error(np + 1 > n_ctx_ ? "context full" : "internal: a slot's state and its tokens differ"));
                    d->fin = true;
                    d->cv.notify_all();
                    continue;
                }
                A.push_back(d);
            }
        }
        if (A.empty()) return;
        const auto tc = clk::now();
        const int n = (int) A.size();
        std::vector<Part> part((size_t) n);
        double ctx0 = 0;   // the pass's context without drafts: a column a slot
        for (Dec * d : A) ctx0 += m.n_past_of(d->S->id) * 1e-3;
        const double lam = brate_.lambda(n / (cost_.ms(n) + cost_.ctx_ms(ctx0)));
        int32_t d[Glimmer::NMAX];
        for (int i = 0; i < n; ++i) {
            Part & p = part[(size_t) i];
            Dec & D = *A[(size_t) i];
            Slot & S = *D.S;
            p.d = &D;
            p.np = m.n_past_of(S.id);
            const int room = std::min({Glimmer::NMAX - 1, D.max_new - D.n_out, n_ctx_ - p.np - 2});
            p.dfl_ok = D.spec >= 2 && dft_ && room > 0 && S.dctx.hi == p.np;
            int nd = 0;
            if (D.spec >= 1 && room > 0 && lk_on) {
                const int nh = (int) S.cur.size() + 1;
                auto h = [&](int k) { return k < nh - 1 ? S.cur[(size_t) k] : D.pend; };
                int c = 0;
                int len = LookupCtl::find(h, nh, d, std::min(room, lk_n), c);
                if (len == 0 && D.alt && !D.alt->empty()) len = LookupCtl::find_in(*D.alt, h, nh, d, std::min(room, lk_n), c);
                if (len > 0 && c > 0) {
                    p.lk_len = len;
                    if (!p.dfl_ok || S.gate.take(len)) { nd = c; p.src = 1; }
                    else { p.lk_c = c; std::copy(d, d + c, p.lkd); }
                }
            }
            if (nd == 0 && D.spec >= 2 && dft_ && room > 0) {
                if (S.dctx.hi != p.np) {
                    if (!D.warned) {
                        D.warned = true;
                        fprintf(stderr, "g9-server: %sMuse Glimmer: the drafter holds positions to %d, the state %d: no DFlash-2 drafts this reply\n", D.sl.c_str(),
                                S.dctx.hi, p.np);
                    }
                } else {
                    // drafts without a drafter pass: the last draft's lattice, walked on from the pending token (when it is one
                    // of that row's candidates), worth what its calibrated chances say
                    int cn = 0, ckind = 0;
                    int32_t cd[dfl2::P];
                    float cconf[dfl2::P];
                    double cv = 0;
                    if (carry_ && adapt_ && n > 1) {   // several chats writing; for one chat alone it measured as a loss
                        cn = std::min(room, lat_walk(S, D.pend, p.np, cd, cconf, ckind));
                        for (int k = 0; k < cn; ++k) if (cd[k] < 0) { cn = k; break; }
                        if (cn > 0) {
                            double cP[dfl2::P];
                            std::vector<int> tk;
                            g9draft::chain(cal_[2 * ckind + (D.greedy ? 0 : 1)], cconf, cn, cP);
                            cv = g9draft::pick({g9draft::Offer{cP, cn, cost_.ctx_ms(p.np * 1e-3)}}, n, n + cn, cost_, lam, tk);
                        }
                    }
                    // only in a pass that would have no drafts (the drafter is backing off)
                    if (adapt_ && !S.worth.draft()) {
                        if (cn > 0 && cv > 0) {
                            nd = cn; p.src = 3; p.kind = ckind; p.nd_all = cn;
                            std::copy(cd, cd + cn, d); std::copy(cconf, cconf + cn, p.conf);
                        } else ++D.n_skip;
                    } else {
                        const auto ta = clk::now();
                        nd = std::min(room, dft_->draft(S.dctx, D.pend, p.np, d, p.conf));
                        p.draft_ms = std::chrono::duration<double, std::milli>(clk::now() - ta).count();
                        D.dfl_ms += p.draft_ms;
                        draft_ms_ += (p.draft_ms - draft_ms_) * (draft_ms_ > 0 ? 0.1 : 1.0);
                        if (carry_) { memcpy(S.lat, dft_->lattice(), sizeof(S.lat)); S.lat_pos = p.np; }
                        for (int k = 0; k < nd; ++k) if (d[k] < 0) { nd = k; break; }
                        p.nd_all = nd;
                        if (nd > 0) p.src = 2;
                    }
                }
            }
            if (nd == 0 && p.lk_c > 0) { nd = p.lk_c; p.src = 1; std::copy(p.lkd, p.lkd + p.lk_c, d); }
            for (int k = 0; k < nd; ++k) if (d[k] < 0) { nd = k; break; }   // never an image row's placeholder
            if (nd == 0 && p.src < 2) p.src = 0;
            p.nd = nd;
            p.in[0] = D.pend;
            for (int k = 0; k < nd; ++k) p.in[1 + k] = d[k];
        }
        // the columns: every slot's pending token, and of the drafts those that are worth theirs
        {
            const int room = m.multi_max() - n;
            std::vector<g9draft::Offer> off((size_t) n);
            for (int i = 0; i < n; ++i) {
                Part & p = part[(size_t) i];
                if (p.src >= 2 && adapt_) g9draft::chain(cal_[2 * p.kind + (p.d->greedy ? 0 : 1)], p.conf, p.nd, p.P);
                else { double q = 1.0; for (int k = 0; k < p.nd; ++k) { q *= p.src == 1 ? p.d->S->lk_keep() : 0.98; p.P[k] = q; } }
                off[(size_t) i] = g9draft::Offer{p.P, p.nd, cost_.ctx_ms(p.np * 1e-3)};
            }
            std::vector<int> take;
            if (adapt_) g9draft::pick(off, n, n + room, cost_, lam, take);
            else {   // every draft, while the pass has columns (shared out evenly)
                take.assign((size_t) n, 0);
                for (int left = room, any = 1; left > 0 && any;) {
                    any = 0;
                    for (int i = 0; i < n && left > 0; ++i) if (take[(size_t) i] < part[(size_t) i].nd) { ++take[(size_t) i]; --left; any = 1; }
                }
            }
            for (int i = 0; i < n; ++i) {
                Part & p = part[(size_t) i];
                if (p.src >= 2 && take[(size_t) i] < p.nd) { ++p.d->n_cut; p.d_next = p.in[1 + take[(size_t) i]]; }
                p.nd = take[(size_t) i];
            }
        }
        std::vector<Glimmer::MultiSeg> segs((size_t) n);
        std::vector<int32_t> in;
        int C = 0;
        bool timed = true;
        for (int i = 0; i < n; ++i) {
            Part & p = part[(size_t) i];
            p.col0 = C;
            segs[(size_t) i] = {p.d->S->id, 1 + p.nd};
            in.insert(in.end(), p.in, p.in + 1 + p.nd);
            C += 1 + p.nd;
            if (p.d->tkK < 1) timed = false;
        }
        const auto tv = clk::now();
        m.forward_multi(segs.data(), n, in.data());
        // readback: one argmax for all rows when a greedy slot is there; a sampling slot's top-k (or rows) below
        std::vector<int32_t> ids;
        bool any_greedy = false;
        for (Part & p : part) any_greedy = any_greedy || p.d->greedy;
        if (any_greedy) { ids.resize((size_t) C); m.argmax_rows(C, ids.data()); }
        std::vector<int> keep((size_t) n);
        std::vector<int32_t> next((size_t) n);
        for (int i = 0; i < n; ++i) {
            Part & p = part[(size_t) i];
            Dec & D = *p.d;
            Sampler & smp = *D.smp;
            int a = 0;
            if (D.greedy) {
                const int32_t * id = ids.data() + p.col0;
                while (a < p.nd && id[a] == p.in[1 + a]) ++a;
                next[(size_t) i] = id[a];
                for (int j = 0; j < a; ++j) smp.accept(p.in[1 + j]);
                smp.accept(id[a]);
            } else if (D.tkK > 1) {
                bki_.resize((size_t) Glimmer::NMAX * 64); bkv_.resize((size_t) Glimmer::NMAX * 64);
                m.topk_rows(m.logits_n(p.col0), 1 + p.nd, D.tkK, bki_.data(), bkv_.data());
                for (int k = 0;; ++k) {
                    const int32_t y = smp.sample_topk(&bki_[(size_t) k * D.tkK], &bkv_[(size_t) k * D.tkK], D.tkK);
                    smp.accept(y);
                    if (k < p.nd && y == p.in[1 + k] && !glimmer_end(y)) { ++a; continue; }
                    next[(size_t) i] = y;
                    break;
                }
            } else {
                const int V = m.n_vocab();
                blg_.resize((size_t) V);
                for (int k = 0;; ++k) {
                    m.row_to_host(m.logits_n(p.col0 + k), blg_.data());
                    const int32_t y = smp.sample(blg_.data());
                    if (D.lp && !glimmer_end(y)) D.lps.push_back(token_logprob(blg_.data(), V, y, D.logprobs));
                    smp.accept(y);
                    if (k < p.nd && y == p.in[1 + k] && !glimmer_end(y)) { ++a; continue; }
                    next[(size_t) i] = y;
                    break;
                }
            }
            p.a = a;
            keep[(size_t) i] = 1 + a;
        }
        const double pass_ms = std::chrono::duration<double, std::milli>(clk::now() - tv).count();
        m.commit_multi(keep.data());
        // each slot's accepted rows into its own drafter context
        if (dft_) {
            const size_t TW = (size_t) dfl2::TW;
            for (int i = 0; i < n; ++i) {
                Part & p = part[(size_t) i];
                DFlash2Ctx & cx = p.d->S->dctx;
                const int rows = 1 + p.a;
                dft_->ingest(cx, m.tap_buffer() + (size_t) p.col0 * TW, rows, p.np);
            }
        }
        const double cyc_ms = std::chrono::duration<double, std::milli>(clk::now() - tc).count();
        int tokens = 0;
        for (int i = 0; i < n; ++i) {
            Part & p = part[(size_t) i];
            Dec & D = *p.d;
            Slot & S = *D.S;
            const int a = p.a;
            S.cur.insert(S.cur.end(), p.in, p.in + 1 + a);
            S.np = p.np + 1 + a; S.min_rw = m.min_rewind_of(S.id);   // what choose() reads once the slot is idle
            if (dft_ && S.dctx.hi > p.np + 1 + a) DFlash2Drafter::trim(S.dctx, p.np + 1 + a);
            tokens += 1 + a;
            ++D.cycles; D.accepted += a;
            if (p.src == 1) { ++D.n_lk; D.dr_lk += p.nd; D.acc_lk += a; S.lk_kept = S.lk_kept * 0.98 + a; S.lk_miss = S.lk_miss * 0.98 + (a < p.nd ? 1 : 0); }
            else if (p.src == 2) { ++D.n_dfl; D.dr_dfl += p.nd; D.acc_dfl += a; }
            else if (p.src == 3) { ++D.n_car; D.dr_car += p.nd; D.acc_car += a; }
            else ++D.n_plain;
            // the walk goes on (the same drafts as before) when every draft in the pass was kept and the next token is its pick
            S.lat_next = p.src >= 2 && a == p.nd && p.d_next >= 0 && next[(size_t) i] == p.d_next ? p.d_next : -1;
            // the lookup's gate: this slot's part of the pass (its columns' share of the pass, its own draft)
            const double own_ms = pass_ms * (1 + p.nd) / C + p.draft_ms;
            if (p.dfl_ok && p.lk_len > 0 && (p.src == 1 || p.src == 2)) S.gate.seen(p.lk_len, p.src == 1, p.nd, a, own_ms);
            if (adapt_ && p.nd_all > 0) {
                g9draft::Calib & cal = cal_[2 * p.kind + (D.greedy ? 0 : 1)];
                for (int k = 0; k < a; ++k) cal.seen(p.conf[k], true);
                if (a < p.nd) cal.seen(p.conf[a], false);
                if (p.src == 2) S.worth.seen(a - lam * (cost_.ms(C) - cost_.ms(C - p.nd) + cost_.ctx_ms(p.nd * p.np * 1e-3)), lam * draft_ms_);
            }
        }
        if (adapt_) {
            double ctx = 0;
            for (const Part & p : part) ctx += (1 + p.nd) * (p.np * 1e-3);
            if (timed) cost_.seen(C, pass_ms, ctx);
            brate_.seen(tokens, cyc_ms);
        }
        ++bpasses_; bcols_ += C; bslots_ += n;
        std::lock_guard<std::mutex> lk(bm_);
        dec_ms_ += cyc_ms;
        scv_.notify_all();
        for (int i = 0; i < n; ++i) {
            Part & p = part[(size_t) i];
            Dec & D = *p.d;
            bool go = true;
            for (int j = 0; j < p.a && go; ++j) go = hand(D, p.in[1 + j]);
            if (go) { D.pend = next[(size_t) i]; hand(D, D.pend); }
            D.cv.notify_all();
        }
    }

    // DFlash-2's tap copies and ingest, for the passes of this turn (a turn's start and end put them back on)
    void set_tap(bool on) {
        if (on == tap_on_) return;
        m_->set_tap_enabled(on);
        tap_on_ = on;
    }
    // in the slot's turn
    void reset_state(Slot & S) {
        try { m_->reset(); } catch (...) {}
        S.cur.clear(); S.cur_imgs.clear();
        if (dft_) S.dctx.reset();
        if (S.ck) S.ck->clear();   // the global layers' rows may be anything
    }
    // after an error in S's request, in a turn or not: only this slot starts over. Without a turn (it could not be taken) the
    // tokens are forgotten, so the next request reads its whole prompt into the slot
    void fail_slot(std::optional<Turn> & turn, Slot & S) {
        try { if (!turn) turn.emplace(*this, S); } catch (...) {}
        if (turn) reset_state(S);
        else { S.cur.clear(); S.cur_imgs.clear(); }
        turn.reset();
    }
    // the prefix of the prompt T a slot's tokens share (image spans by identity, a span whole or not at all), at most all but
    // T's last token
    static size_t shared(const Slot & S, const std::vector<int32_t> & T, const std::vector<ImgKey> & req) {
        size_t L = 0;
        while (L < S.cur.size() && L < T.size() && S.cur[L] == T[L]) ++L;
        L = std::min(L, img_agree(S.cur_imgs, req, L));
        L = std::min(L, T.size() - 1);
        for (auto & k : req) if ((size_t) k.at < L && L < (size_t) (k.at + k.rows)) return (size_t) k.at;   // back to the span's start
        return L;
    }
    // the slot for a prompt (SlotGate::acquire's pick: under the gate's lock, reading idle slots only). What a slot would
    // really give: the shared prefix if its state can go back to it, else its longest checkpoint there (text prompts'). Then
    // pick_slot (g9-turn.h): the slot whose chat the prompt goes on with (G9_GL_SLOT_KEEP, 50: it keeps at least that
    // percentage of the slot's tokens; 0: the longest reuse always), else the least recently used one.
    int choose(const std::vector<int32_t> & T, const std::vector<ImgKey> & req, const std::vector<bool> & busy, const std::vector<uint64_t> & used) const {
        std::vector<g9turn::SlotView> v(S_.size());
        for (size_t s = 0; s < S_.size(); ++s) {
            v[s].idle = !busy[s]; v[s].used = used[s];
            if (busy[s]) continue;
            const Slot & S = *S_[s];
            v[s].held = S.cur.size();
            size_t L = S.np == (int) S.cur.size() ? shared(S, T, req) : 0;
            if (L > 0 && L < S.cur.size() && (int) L < S.min_rw) L = S.ck ? S.ck->longest(std::vector<int32_t>(T.begin(), T.begin() + L)) : 0;
            v[s].reuse = L;
        }
        return g9turn::pick_slot(v, slot_keep_);
    }

    // ---- checkpoints: rank 0's rings, DFlash-2's ring, its bounds (a small buffer, so they travel with the bytes); then rank 1's.
    // A store a slot (the regions are the slot's own buffers), the host budget shared out over the slots
    void init_ckpt() {
        if (getenv("G9_GL_CKPT") && atoi(getenv("G9_GL_CKPT")) == 0) return;
        if (const char * e = getenv("G9_GL_CKPT_MIN")) ck_min_ = std::max(1, atoi(e));
        size_t b[2] = {0, 0};
        for (auto & Sp : S_) {
            Slot & S = *Sp;
            m_->select(S.id);
            S.part[0] = m_->state_regions(0);
            S.part[1] = m_->state_regions(1);
            if (dft_) {
                S.dctx.ring.alloc(DFlash2Ctx::bytes());
                S.dctx.reset();
                S.part[0].push_back({S.dctx.ring.p, S.dctx.ring.n});
            }
            G9_CK(hipSetDevice(dev_));
            S.bounds.alloc(sizeof(DFlash2Ctx::Bounds));
            S.part[0].push_back({S.bounds.p, sizeof(DFlash2Ctx::Bounds)});
            std::vector<StateRegion> all = S.part[0];
            all.insert(all.end(), S.part[1].begin(), S.part[1].end());
            b[0] = b[1] = 0;
            for (int k = 0; k < 2; ++k) for (auto & x : S.part[k]) b[k] += x.bytes;
            S.ck = std::make_unique<CheckpointStore>(all, getenv("G9_GL_CKPT_VRAM") ? std::max(0, atoi(getenv("G9_GL_CKPT_VRAM"))) : 0, ckpt_host_bytes() / S_.size());
        }
        m_->select(0);
        fprintf(stderr, "g9-server: Muse Glimmer: %.0f MB a checkpoint%s%s\n", (b[0] + b[1]) / 1048576.0,
                sys_checkpoint ? ", one where the system prompt ends" : "", edit_checkpoint ? ", one before the last message's end" : "");
        if (chat_resume_mb > 0) {   // one archive for all slots: a conversation comes back in whichever slot its request takes
            const int ranks = S_[0]->part[1].empty() ? 1 : 2;
            for (int k = 0; k < ranks; ++k) arch_[k] = std::make_unique<ConvArchive>((chat_resume_mb << 20) / ranks, b[k]);
            part_bytes_ = b[0];
            fprintf(stderr, "g9-server: Muse Glimmer: chat resume: up to %zu MB of host RAM\n", chat_resume_mb);
        }
    }
    hipStream_t part_stream(int k) const { return k ? m_->peer_stream() : m_->stream(); }
    void put_bounds(Slot & S) {   // before a copy of the state
        const DFlash2Ctx::Bounds b = S.dctx.bounds();
        G9_CK(hipMemcpyWithStream(S.bounds.p, &b, sizeof(b), hipMemcpyHostToDevice, m_->stream()));
    }
    void got_state(Slot & S, int n) {   // the regions hold the state at n tokens again
        DFlash2Ctx::Bounds b{};
        G9_CK(hipMemcpyWithStream(&b, S.bounds.p, sizeof(b), hipMemcpyDeviceToHost, m_->stream()));
        m_->set_restored(n);
        if (dft_) S.dctx.set_bounds(b);
    }
    // the longest checkpoint within T[0 .. L), its images the request's; its length (0: none, the state as it was)
    size_t restore(Slot & S, const std::vector<int32_t> & T, size_t L, const std::vector<ImgKey> & req) {
        if (!S.ck || L == 0) return 0;
        const size_t n = S.ck->restore_longest(std::vector<int32_t>(T.begin(), T.begin() + L), m_->stream(),
                                               [&](const std::vector<int32_t> & p, const std::string & id) { return id == img_ident(req, p.size()); });
        if (n > 0) got_state(S, (int) n);
        return n;
    }
    // --sys-checkpoint: the prompt's first message is the system prompt with the tools (glimmer_chat render): it ends where the second one starts
    static int sys_end(const std::vector<int32_t> & T, int given) {
        if (given > 0) return given;
        for (size_t i = 0, k = 0; i < T.size(); ++i) if (T[i] == g9::glimmer::tok::kStart && ++k == 2) return (int) i;
        return 0;
    }

    // ---- chat resume (as Engine::archive): the conversation the slot's state holds, past `keep` tokens about to be rewritten. Its
    // checkpoints there and the state itself, with the global layers' rows; each card's part in its own archive. In the slot's turn
    void archive(Slot & S, size_t keep) {
        Glimmer & m = *m_;
        const size_t lim = S.cur.size(), least = keep + (size_t) std::max(1, chat_resume_min);
        if (m.n_past() != (int) lim || lim < least) return;
        std::vector<ConvArchive::Point> pts[2];
        size_t n = 0;
        S.ck->each_prefix_of(S.cur, least - 1, lim, [&](size_t k, const void * p, bool host) {
            pts[0].push_back({k, p, host});
            pts[1].push_back({k, (const uint8_t *) p + part_bytes_, host});
            n = std::max(n, k);
        });
        if (n < lim) { put_bounds(S); for (auto & p : pts) p.push_back({lim, nullptr, false}); n = lim; }
        if (std::any_of(S.cur.begin(), S.cur.begin() + n, [](int32_t t) { return t < 0; })) return;   // image rows
        const auto ta = clk::now();
        bool ok = true;
        for (int k = 0; k < 2 && ok; ++k)
            if (arch_[k]) ok = arch_[k]->put(S.cur, m.seq_regions(k, (int) n), pts[k], part_stream(k), S.part[k]);
        fprintf(stderr, "g9-server: Muse Glimmer: chat resume: %s %zu tokens (%zu states) in %.1f ms; %zu kept, %.0f MB\n", ok ? "kept" : "could not keep", n,
                pts[0].size(), std::chrono::duration<double, std::milli>(clk::now() - ta).count(), arch_[0]->entries(),
                (arch_[0]->bytes_used() + (arch_[1] ? arch_[1]->bytes_used() : 0)) / 1048576.0);
    }
    // a kept conversation that covers more of T than the L tokens (or the checkpoint below them) this slot can give; L: what it then holds
    bool resume(Slot & S, const std::vector<int32_t> & T, size_t & L) {
        Glimmer & m = *m_;
        const bool here = m.n_past() == (int) S.cur.size() && (L == S.cur.size() || m.rewind_floor((int) L) == (int) L);
        const size_t have = here ? L : S.ck->longest(std::vector<int32_t>(T.begin(), T.begin() + L));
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
            if (arch_[k]) arch_[k]->load(ref[k], m.seq_regions(k, (int) n), S.part[k], part_stream(k));
        got_state(S, (int) n);
        S.cur.assign(T.begin(), T.begin() + n);
        S.cur_imgs.clear();
        S.ck->clear();   // taken over the rows just replaced
        S.ck->save(S.cur, m.stream());
        L = n;
        fprintf(stderr, "g9-server: Muse Glimmer: chat resume: %zu tokens restored from host RAM in %.1f ms\n", n,
                std::chrono::duration<double, std::milli>(clk::now() - ta).count());
        return true;
    }
    GGUFFile f_;
    ModelConfig mc_;
    std::unique_ptr<Glimmer> m_;
    std::unique_ptr<DFlash2Drafter> dft_;
    std::vector<std::unique_ptr<Slot>> S_;
    size_t part_bytes_ = 0;              // a checkpoint's bytes of card 0 (every slot's are as many)
    int ck_min_ = 512;                   // G9_GL_CKPT_MIN
    std::unique_ptr<ConvArchive> arch_[2];   // all slots', used in turns
    int n_ctx_, dev_ = 0;
    int slot_keep_ = 50;                 // G9_GL_SLOT_KEEP
    g9turn::SlotGate gate_;              // which request has which slot
    g9turn::TurnLock turn_;              // the GPU. Never taken while waiting in gate_, and gate_ never inside a turn
    // a turn's own (written by the thread that holds turn_)
    Slot * act_ = nullptr;               // the slot whose turn it is: the tap callbacks' drafter context
    bool defer_tap_ = false;             // the pass's taps are ingested after the verify (the accepted rows only)
    bool tap_on_ = true;                 // Glimmer::set_tap_enabled's value
    // draft lengths (g9-draftlen.h, G9_GL_DRAFT_ADAPT, default 1; 0: every draft the drafter gives is verified). The engine's:
    // written in turns
    bool adapt_ = !getenv("G9_GL_DRAFT_ADAPT") || atoi(getenv("G9_GL_DRAFT_ADAPT")) != 0;
    g9draft::PassCost cost_;             // ms of a verify pass by its columns and context
    // drafts kept by the drafter's confidence: [kind][greedy requests, sampled ones]; kind 0 a new draft, 1 its walk continued in a
    // later pass, 2 a walk from another token of its lattice (lat_walk)
    g9draft::Calib cal_[6];
    bool carry_ = !getenv("G9_GL_DRAFT_CARRY") || atoi(getenv("G9_GL_DRAFT_CARRY")) != 0;
    double draft_ms_ = 0;                // a DFlash-2 draft
    // batched decode
    bool batch_ = false;                 // G9_GL_BATCH
    int share_ = 35;                     // G9_GL_DEC_SHARE: % of the GPU's time the decoding slots keep while a prompt is read
    int backlog_ = 256;                  // tokens a slot may be ahead of its client
    std::thread bth_;
    std::mutex bm_;                      // dec_, each Dec's shared part, dec_ms_, dec_ready_
    std::condition_variable bcv_, scv_;  // the loop's; share_wait's
    std::vector<Dec *> dec_;             // the slots that are writing
    bool bstop_ = false;
    int dec_ready_ = 0;
    double dec_ms_ = 0;                  // the passes' time so far
    g9draft::Rate brate_;                // tokens a ms of the recent passes, all slots
    std::vector<int32_t> bki_;
    std::vector<float> bkv_, blg_;
    long bpasses_ = 0, bcols_ = 0, bslots_ = 0;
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
