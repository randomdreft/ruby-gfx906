// Muse Glimmer 1.5 (arch "muse-glimmer") forward pass on one card or the two-card tensor split (G9_TSPLIT=a,b).
// The arithmetic is llama.cpp's src/models/muse-glimmer.cpp (the KLD reference); GlimmerConfig (config.h) has the block.
//
// Passes: decode (1 token), forward_n (1 .. NMAX tokens, not committed: speculative verify), prefill (chunks of
// prefill_chunk tokens through the int8 / fp16 GEMMs, committed). decode and forward_n run the same q8_1 matvecs and
// the same attention kernel, so a forward_n column's logits are decode()'s bit for bit (g9-gen --check-n).
//
// KV cache, f16 [row][n_head_kv][128]: a global (NoPE) layer keeps every position (row = position); the sliding-window
// layers a ring of W = n_swa - 1 + max(prefill_chunk, NMAX) rows, position p in row p % W (nothing is ever moved). The ring
// holds the last W positions a pass wrote (swa_base(): the oldest of them), committed or not, so a rewind (set_n_past) is
// possible down to min_rewind(): W - n_swa + 1 tokens (the prefill chunk) below the furthest position once it has wrapped.
// Further back: state_regions() / set_restored(), a copy of the rings taken at that length (g9-server's checkpoints).
//
// Sequences (GlimmerOptions::n_slots, g9-server --slots N): each has its own KV cache and its own n_past() and swa_base();
// the weights, the pass buffers, the logits and the taps are the model's. select(slot) makes one of them the current one:
// every call here (passes, rewinds, state_regions, ..) is about the current sequence, and one pass runs at a time, so a
// caller with several sequences takes turns (g9-server-glimmer.inc). One slot: nothing is allocated or done for it.
//
// forward_multi (g9-server's batched decode, G9_GL_BATCH): one pass whose columns belong to several sequences, each at its
// own position. k_gl_qk<true> / k_gl_attn<.., true> take a column's position, ring wrap and its sequence's K / V from a
// table the pass writes (cols_) and a fixed one (kvt_); every other kernel is column-local already. With G9_GL_W4=1 a
// column's logits are decode()'s of that sequence alone, bit for bit (g9-gen --check-multi).
//
// Hooks for DFlash2 (phase 2) and vision (phase 3):
//   - set_tap_layers: the residual stream entering the listed layers (llama.cpp's t_layer_inp[il], what dflash2 reads
//     for target_layers), captured by every pass into tap_buffer() [tap_rows()][n_taps * n_embd] on the home card;
//     on_tap, when set, is called after each pass is queued (each prefill chunk too) with the rows' device pointer.
//   - prefill_embd / step_embd / forward_n_embd: rows of input embeddings (host, n_embd floats each, as llama.cpp's
//     build_inp_embd gives them: token_embd rows or the projector's image rows) instead of token ids; the unweighted
//     embedding rms norm is applied to every row as to token rows. embed_host() gives the token rows for merging.
//   - forward_n up to NMAX = 24 columns (matvecs in launches of <= CMAX columns, mv_wide.inc's 5..8-column kernels) for
//     MTP-free speculative verify: prompt lookup (g9-gen --lookup, G9_LOOKUP_STRIP in g9-server) or DFlash2 drafts.
//
// Wave 2A speed knobs (env, read at construction):
//   G9_GL_W4=n (default 2)    forward_n / prefill heads / lm_head_raw of >= n columns run the Q4_K matvecs through k_gl_w4
//                             (gl_w4.{h,hip}): the weights read once for up to 16 columns, the q8_1 products in packed int16
//                             (v_pk_mad_i16, no v_dot4 on gfx900). Exact integer dot products, the float sums grouped
//                             differently from mv_q8's (no bug: test_dflash2 [4]), so at n = 2 a verify column's logits are
//                             not decode()'s bits, and 52 layers of q8_1 re-quantisation grow the last-bit gap to ~0.2 in the
//                             logits. n = 1: decode runs every Q4_K product there too (no mv_q8_glu / mv_q8_pair), and since a
//                             k_gl_w4 column's sum does not depend on the launch's width, forward_n == decode() bit for bit
//                             again (g9-gen --check-n), at whatever decode speed k_gl_w4<1> has. 0: off (mv_q8 everywhere).
//   G9_GL_PF_PIPE=n (0: off)  tensor split: prompts of n tokens or more are read as a pipeline of the two cards (pipeline.inc);
//                             G9_GL_PF_PIPE_KEEP_MB (1024): what must stay free on each card beside its extra weights
//   G9_GL_VERIFY_GEMM=n (0)   forward_n of >= n columns through the prefill GEMM (fp16 dequant + rocBLAS) instead.
//   G9_GL_GEMM_F16 (1)        set G9_GEMM_F16=1 (unless already set): fp16 products for every K (Glimmer's 6656 / 9984 are
//                             past gemm.hip's 4096 default, which ran them at half rate in fp32).
//   G9_GL_GEMM_OWNQ (1)       the prefill GEMM's dequantising stream on a hardware queue of its own (overlaps rocBLAS).
//   G9_RS_P2P (2)             tensor split all-reduce buffers in the reading card's VRAM, written over P2P (tsplit.inc).
#pragma once
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include "ckpt.h"
#include "config.h"
#include "gguf_file.h"
#include "model.h"
#include "gl_w4.h"

namespace g9 {

class Gemm;
struct GlTsGroup;
struct GlTsComm;
struct GlPipe;
struct GlPipeSum;

struct GlimmerOptions {
    int n_ctx = 4096;
    int prefill_chunk = 512;   // tokens a prefill chunk (GEMM); G9_PCHUNK overrides
    int n_slots = 1;           // sequences, each with a KV cache of n_ctx tokens (select)
    int n_batch = 0;           // columns a forward_multi at most (0: NMAX; up to BMAX. Past NMAX: wider logits / attention scratch)
};

bool glimmer_is_mat(const TensorInfo & t);   // the tensors Glimmer uploads as matrices (Weights::load is_mat)

class Glimmer {
public:
    static constexpr int NMAX = 24;   // columns a forward_n (wide verify)
    static constexpr int BMAX = 64;   // columns a pass on the matvecs at most
    static constexpr int CMAX = 8;    // columns a matvec launch
    static constexpr int MAX_TAPS = 8;

    Glimmer(const GGUFFile & f, const GlimmerConfig & c, const GlimmerOptions & o);
    ~Glimmer();

    const GlimmerConfig & cfg() const { return c_; }   // this rank's (half-width under the tensor split)
    const GlimmerConfig & cfg_full() const { return c0_; }
    int n_vocab() const { return c0_.n_vocab; }
    int n_embd() const { return c0_.n_embd; }
    int n_ctx() const { return o_.n_ctx; }
    int n_past() const { return n_past_; }
    int pchunk() const { return pm_; }
    hipStream_t stream() const { return st_; }
    hipStream_t peer_stream() const;                  // rank 1's stream (null when not tensor-split)
    bool tsplit() const { return comm_ != nullptr; }
    int home_device() const { return dev_; }          // rank 0's card: the logits, taps and lm head live here
    Gemm * gemm_ptr() { return gemm_.get(); }         // rank 0's prefill GEMM (on stream()); a drafter on this card may share it

    // ---- sequences: the one every other call is about. Its KV, n_past() and swa_base() are swapped in (no copy, no
    // synchronisation: the buffers stay where they are); forward_n's uncommitted rows and the taps of the last pass are dropped
    int n_slots() const { return (int) seqs_.size(); }
    int slot() const { return sel_; }
    void select(int slot);

    void reset();                     // empty sequence
    void set_n_past(int n);           // rewind (or confirm) to n tokens; throws below min_rewind()
    int min_rewind() const;           // the shortest prefix whose sliding-window rows are all still held (0: any)
    // the longest prefix <= want this state can go back to without throwing: want itself when want >= min_rewind() (or 0),
    // else 0 (reset: the sliding-window rows of shorter prefixes are gone). A server's prefix reuse calls set_n_past on it.
    int rewind_floor(int want) const { return want <= 0 ? 0 : want >= min_rewind() ? want : 0; }
    int swa_base() const { return sbase_; }   // the oldest position the sliding-window rings hold
    int swa_rows() const { return W_; }

    // ---- checkpoints (ckpt.h) of a state at n_past(): what a rewind below min_rewind() cannot rebuild
    // state_regions(rank): the sliding-window rings on card `rank` (0: home; 1: peer, empty when not tensor-split).
    // seq_regions(rank, n): rows [0, n) of the global layers on card `rank` (ConvArchive, whole-conversation resume).
    // set_restored(n): called after the regions of a checkpoint / archive at n tokens are copied back to the cards.
    std::vector<StateRegion> state_regions(int rank = 0) const;
    std::vector<StateRegion> seq_regions(int rank, int n) const;
    void set_restored(int n);

    // ---- decode: one token at n_past; returns its device logits (home card; n_vocab floats), n_past + 1
    const float * decode(int32_t token);
    const float * step_embd(const float * embd);   // one input row (host, n_embd floats) instead of a token

    // ---- speculative verify: n (1 .. NMAX) tokens at n_past .. n_past + n - 1, not committed (KV rows written for
    // all n). logits_n(i): token i's device logits. commit(a): keep the first a (0 .. n) of them.
    void forward_n(const int32_t * toks, int n);
    void forward_n_embd(const float * rows, int n);
    void commit(int a);
    const float * logits_n(int i) const;

    // ---- one pass for several sequences (g9-server's batched decode): segment i is n consecutive tokens of sequence
    // `slot` at that sequence's own n_past (each slot at most once), the columns in segment order, multi_max() in all; the
    // current sequence (select) stays what it is. Not committed: commit_multi(a) keeps the first a[i] columns of segment i.
    // logits_n(c) / argmax_rows / topk_rows: column c's; tap_buffer() row c: its taps (no on_tap call: the caller hands the
    // rows of each segment to its own drafter context). A column's kernels read and write its own sequence's cache only, and
    // every other kernel of a pass is column-local, so with multi_exact() a column's logits are those of forward_n /
    // decode() of its sequence alone, bit for bit, whatever the other columns are (g9-gen --check-multi).
    struct MultiSeg { int slot, n; };
    void forward_multi(const MultiSeg * segs, int nseg, const int32_t * toks);
    void commit_multi(const int * a);
    int multi_max() const { return nb_; }
    bool multi_exact() const { return mv_exact(); }
    int n_past_of(int slot) const { return slot == sel_ ? n_past_ : seqs_[(size_t) slot].n_past; }
    int min_rewind_of(int slot) const { const int sb = slot == sel_ ? sbase_ : seqs_[(size_t) slot].sbase; return sb > 0 ? sb + c_.n_swa - 1 : 0; }

    // ---- prefill: n tokens at n_past .., committed, in chunks of pchunk() (fewer than G9_PF_MIN (25) tokens: forward_n's
    // matvecs). all_logits (host, n x n_vocab floats, optional): every token's logits. Returns the last token's device logits.
    const float * prefill(const int32_t * toks, int n, float * all_logits = nullptr);
    const float * prefill_embd(const float * rows, int n, float * all_logits = nullptr);   // host rows [n][n_embd]
    void embed_host(const int32_t * toks, int n, float * out) const;   // token_embd rows (host) [n][n_embd]
    // n more tokens of a prompt whose last token comes in a later call (`more`: how many are known to follow, 0 unknown): no
    // logits, and the tensor split may read them as a pipeline (G9_GL_PF_PIPE, pipeline.inc), which leaves the last chunk's
    // upper layers to the next call. Every call that needs this sequence's state finishes them first.
    void prefill_more(const int32_t * toks, int n, int more = 0);
    bool pf_pipe() const { return pipe_ != nullptr; }
    void prefill_sync() { if (pipe_) pipe_gate(-1); }   // the state is whole before a copy of regions taken earlier (checkpoints)

    // ---- logits on the host (synchronous)
    void logits_to_host(float * out) const { row_to_host(logits_n(0), out); }   // the last decode / row 0 of a forward_n
    void row_to_host(const float * row, float * out) const;
    void argmax_rows(int n, int32_t * ids);                 // rows 0 .. n - 1 of the last pass (lowest id among equal maxima)
    void topk_to_host(int K, int32_t * ids, float * vals);  // row 0, K <= 64, largest first (ties: lower id)
    void topk_rows(const float * src, int nrows, int K, int32_t * ids, float * vals);   // device rows n_vocab apart

    // ---- the raw lm head (rank 0, the home card): out[r][v] = output.weight . h[r] for r < n, v < n_vocab, WITHOUT the
    // logit scale and softcap (DFlash2Target::lm_head: the drafter applies its own). h: n rows of n_embd floats on the home
    // card (already output-normed); hq8: the same rows as q8_1 (n_embd / 32 blocks a row) or null (quantised here, own
    // scratch: the pass buffers are untouched); ld: floats between out rows (n_vocab when 0); st: null = stream().
    void lm_head_raw(const float * d_h, int n, float * d_out) { lm_head_raw(d_h, nullptr, n, d_out, 0, nullptr); }
    void lm_head_raw(const float * d_h, const void * hq8, int n, float * d_out, int64_t ld, hipStream_t st);

    // ---- DFlash2 feature taps (phase 2)
    void set_tap_layers(std::vector<int> layers);           // <= MAX_TAPS layer indices (input of each), in drafter order
    void set_tap_enabled(bool on) { tap_on_ = on; }         // false: skip tap copies & on_tap (e.g. prefill chunks past drafter window)
    const std::vector<int> & tap_layers() const { return taps_; }
    const float * tap_buffer() const;                       // home card, [tap_rows()][n_taps * n_embd] of the last pass
    int tap_rows() const { return tap_n_; }
    int tap_pos0() const { return tap_p0_; }                // position of tap row 0
    // after each pass is queued on stream(): (device rows, rows, first position). Stream-ordered: read them on stream().
    std::function<void(const float * rows, int n, int pos0)> on_tap;

private:
    // lo, hi: the layers this object holds and runs (hi < 0: all). A range: one half of a pipeline stage (pipeline.inc)
    // st: the stream it works on (the real rank's of its card; null: its own)
    struct RankArg { GlTsComm * comm; int rank, dev, lo = 0, hi = -1; hipStream_t st = nullptr; };
    Glimmer(const GGUFFile & f, const GlimmerConfig & c, const GlimmerOptions & o, const RankArg * peer_of);
    // touch: the call reads or writes the current sequence's state (-1), no sequence's (0) or the one a pipeline is reading (1)
    template <class F> auto ts_run(F f, int touch = -1);
    bool ts_fan() const;
    void ts_sum(float * x, size_t n);
    void ts_sum_h(const void * x_in, float * out, size_t n);

    // the pass: nt rows of input embeddings (host) at n_past_ .., n_past_ unchanged; lm: which rows get logits (0 none,
    // 1 the last into row 0, 2 all; host: copied there too). Returns the last row's device logits (rank 0).
    // mvp: on the matvecs and the split-K attention whatever nt (up to nb_ rows; lm 0 or 1), as a decode of each row
    const float * pass(const float * rows, int nt, int lm, float * host, bool mvp = false);
    void pass_multi(const MultiSeg * segs, int nseg, int nt);
    // every Q4_K product of a pass on k_gl_w4 at any width: a matvec pass's row has decode()'s bits
    bool mv_exact() const { return all_w4_ && w4min_ == 1 && vgemm_ == 0; }
    const float * pass_head(int nt, int lm, float * host);
    const float * prefill_any(const int32_t * toks, const float * rows, int n, float * all_logits);
    void upload_rows(const float * rows, int nt);
    void layer(int il, int nt, int p0, bool gemm, bool pf_f16);   // gemm: the matmuls through gemm_ (pf_f16: fused fp16 prefill path)
    void attn_dec(int il, int nt, int p0);    // nt <= nb_: split-K attention (decode / verify / a matvec pass)
    void attn_pf(int il, int nt, int p0);     // prefill chunk: K-tiled online-softmax rocBLAS
    void attn_pf_h(int il, int nt, int p0, const void * q_scaled, const void * fg_gate, int64_t fg_stride, int64_t gate_off, void * ao_h);
    void mv(const DevMat & W, const float * x, const void * xq, float * out, int nt);   // xq: x's q8_1 (null: quantise x)
    // k_gl_w4 (gl_w4.h: gl_w4_mv, one launch for up to 4 Q4_K matrices on the same q8_1 rows) for this Q4_K product of nt columns
    bool use_w4(const DevMat & W, int nt) const { return w4min_ > 0 && nt >= w4min_ && gl_w4_ok(W); }
    void tap(int il, int nt);
    void swa_ring(int p0, int nt);            // before a pass: ring_ for its rows and sbase_ for what remains valid
    int swa_ring_of(int p0, int nt, int & sbase) const;   // the same for a sequence whose oldest held position is sbase: its wrap
    int dec_nch(int nt, int p0, int swa) const;   // key chunks of k_gl_attn for these columns
    const DevMat & M(int il, const char * n) const;
    const float * V(int il, const char * n) const;

    const GGUFFile & f_;
    GlimmerConfig c0_, c_;
    GlimmerOptions o_;
    Weights w_;
    const TensorInfo * emb_ = nullptr;
    const DevMat * lm_ = nullptr;
    hipStream_t st_ = nullptr;
    std::unique_ptr<Gemm> gemm_;
    void * blas_ = nullptr;                   // rocblas_handle (prefill attention)
    int n_past_ = 0, last_n_ = 0, pm_ = 512, pf_min_ = 25;
    int nb_ = NMAX;                           // rows a matvec pass at most (NMAX .. BMAX)
    bool all_w4_ = false;                     // every layer matrix passes gl_w4_ok
    // tensor split: rank 0 owns ts_ (the comm, rank 1's object, its worker); comm_ is set on both
    std::unique_ptr<GlTsGroup> ts_;
    GlTsComm * comm_ = nullptr;
    int rank_ = 0, dev_ = 0;
    // pipeline.inc: prompt reading as a pipeline of two cards (rank 0 owns pipe_; a stage's other half is an object of layers
    // lo_ .. hi_ - 1 only)
    std::unique_ptr<GlPipe> pipe_;
    int lo_ = 0, hi_ = 0, pipe_min_ = 0;
    bool part_ly_ = false, pipe_off_ = false, own_st_ = true;
    GlPipeSum * psum_ = nullptr;              // a stage is running: where its two halves' partials meet
    void pipe_sum(float * x, size_t n);
    bool has_layer(int il) const { return il >= lo_ && il < hi_; }
    bool pipe_skip(const TensorInfo & t) const;
    bool pipe_init();
    int pipe_feed(const int32_t * toks, int n, int more, bool lazy);
    void pipe_step(const int32_t * toks, int nt);
    void pipe_flush(bool forget);
    void pipe_gate(int touch);
    int pipe_in(const MultiSeg * segs, int nseg) const;
    void pipe_head(const int32_t * toks, int nt);
    void pipe_layers(GlPipeSum * sum, int lo, int hi, int nt, int p0, int ring);
    void pipe_move(Glimmer & to, int il, int row, int n, char * host, size_t host_n);
    void pipe_rows(Glimmer & to, int lo, int hi, int p0, int nt, int ring, char * host, bool out);

    // KV: per layer K, V; SWA layers a ring of W_ rows (row = pos % W_), positions >= sbase_ valid. The current sequence's:
    // the others' are parked in seqs_ (select swaps)
    struct Seq { std::vector<DevBuf> kc, vc; int n_past = 0, sbase = 0; };
    std::vector<Seq> seqs_;                   // [n_slots]; seqs_[sel_] is empty while its state is in the members below
    int sel_ = 0;
    void alloc_kv(std::vector<DevBuf> & kc, std::vector<DevBuf> & vc);
    std::vector<DevBuf> kc_, vc_;
    // forward_multi: a column's position / ring wrap / sequence (cols_, written by each pass) and every sequence's K and V
    // by layer (kvt_ [n_layer][n_slots], fixed: select swaps the buffers' owners, not their addresses)
    DevBuf cols_, kvt_;
    bool multi_ = false;                      // a forward_multi pass is being launched (layer / attn_dec)
    int mnch_[2] = {1, 1};                    // its key chunks: global / sliding-window layers
    std::vector<MultiSeg> mseg_;              // the last forward_multi's segments (commit_multi)
    int W_ = 0, sbase_ = 0, ring_ = 0;        // ring_: gl_row's wrap base for the running pass
    int64_t kvrow_ = 0;                       // halves a KV row (n_head_kv * head_dim)

    // pass buffers, T_ rows
    int T_ = 0;
    DevBuf xres_[2], xn_, t_, q8_, q_, k_, v_, g_, ao_, fg_, fu_, logits_, part_;
    int nchmax_ = 128;                        // split-K attention: chunks a token at most (G9_GL_NCH)
    int cur_ = 0;
    float * pin_ = nullptr;                   // pinned input rows (T_ x n_embd)
    hipEvent_t pin_ev_ = nullptr;
    DevBuf as_, ap_, aq_, ao2_;               // prefill attention scratch
    DevBuf ml_, ao_acc_, tile_w_;             // K-tiled online softmax scratch
    size_t att_budget_ = 0;
    int attn_bk_ = 1024;                      // G9_GL_ATTN_BK: key tile size for prefill attention
    bool attn_f16_ = true, pf_f16_ = true, attn_dec_f16_ = true;
    DevBuf lmq8_;                             // lm_head_raw: q8_1 rows of its input
    int lmq8_rows_ = 0;
    DevBuf w4y_, lmw4y_;                      // k_gl_w4 activations: the passes', lm_head_raw's (its own stream)
    int w4min_ = 1, vgemm_ = 0;               // G9_GL_W4, G9_GL_VERIFY_GEMM
    DevBuf amax_, tkv_, tki_;                 // argmax / top-k scratch
    int * amax_h_ = nullptr;                  // pinned
    float * tkv_h_ = nullptr;                 // pinned top-k readback (NMAX x 64)
    int32_t * tki_h_ = nullptr;
    int tk_nb_ = 0;
    // taps
    std::vector<int> taps_;
    std::vector<int> tap_of_;                 // layer -> tap index (-1)
    DevBuf tapb_;
    int tap_n_ = 0, tap_p0_ = 0;
    bool tap_on_ = true;
};

} // namespace g9
