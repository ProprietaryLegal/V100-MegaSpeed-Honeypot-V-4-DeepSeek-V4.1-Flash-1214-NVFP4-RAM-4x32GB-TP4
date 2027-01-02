# The switches

What [`config/engine.env`](../config/engine.env) sets, in its order. Written by `tools/switches.py` from the engine's own table of settings; do not edit it by hand.
Most of them put a kernel of ours in the place of several launches of the plain engine. Off, or not set, the engine takes the plain way.
Where a line ends with a word on the answer: "the same" is the same to the last bit; "last bits" are sums rounded in another order; "guesses only" changes what the
drafter offers or how many of its guesses are kept, never the probabilities the text is drawn from; anything else is said.

## How long one step may take

| Switch | Value | What it does |
|---|---|---|
| `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS` | `900` | Timeout in seconds for execute_model RPC calls in multiprocessing executor (only applies when TP > 1). |

## The experts in RAM and the places for them on the cards

| Switch | Value | What it does |
|---|---|---|
| `RAM_PLACES` | `3840` | Places for experts that each card sets aside before the start has seen what is free; RAM_SPARE_MIB, RAM_HOLES, RAM_CHAT_PAGES and RAM_PROMPT_ROOM add the rest. All experts lie in host memory. |
| `RAM_MISS` | `ask` | What a round does about an expert that is not on the cards: `ask` has the processor compute it; `fetch`, which brings it over PCIe while the layer waits, is in the engine and not built here. The answer: last bits, through which experts lie on the cards. |
| `RAM_BURST` | `400` | Rounds that one V4.1 chat writes in a row while others write too; 0: they take turns round by round. The answer: last bits, through which experts lie on the cards. |
| `RAM_CHATS` | `1` | The keeper counts the uses of every chat's experts apart, so that two chats that write in turns do not take each other's experts away; with VLLM_V41_RAM_BURST only. The answer: last bits, through which experts lie on the cards. |
| `RAM_CHAT_PAGES` | `1` | Pages that the chats do not need at the moment hold experts. The answer: last bits, through which experts lie on the cards. |
| `RAM_DRAFT_HEAD` | `1` | A card keeps its own quarter of the drafter's Markov head alone, 16 MiB of 63 (vllm/models/deepseek_v41/markov_shard.py); needs VLLM_V41_MARKOV_SHARD. The answer: the same. |
| `RAM_EMBED` | `1` | The embedding table lies in host memory, and the cards read its rows there. The answer: the same. |
| `RAM_ENGRAM_NEAR` | `1` | Take and project a round's Engram rows from the layer in front of their reader on, not from the round's opening on: a branch that stays open over many layers makes their launches start later. Needs VLLM_V41_ENGRAM_BESIDE and one stage. The answer: the same. |
| `RAM_FORGET` | `0.998` | How much of an expert's old uses still counts after each further row, one number for the keeper and for prompts. Lower: the set on the cards follows a chat sooner and copies more. The answer: last bits, through which experts lie on the cards. |
| `RAM_HOLES` | `1` | Pages between the weights on which no tensor lies hold experts. The answer: last bits, through which experts lie on the cards. |
| `RAM_HURRY` | `300,96` | ROWS,PLACES: an expert that is worth one more use within so many rows is copied to the cards even while a layer waits for the processor (RAM_PAUSE lets the others stand), and up to so many places are kept empty for such copies. `scripts/ram.sh` hands it to the program. The answer: last bits, through which experts lie on the cards. |
| `RAM_KEEPER` | `1` | The experts on the cards follow the chat: the ones that a round missed are brought over PCIe behind the rounds and take the place of the least useful. Off, the set stays as the last prompt left it. The answer: last bits, through which experts lie on the cards. |
| `RAM_KNOWN` | `60` | When no more than so many rows of a prompt are left to read (7 to 129), the chat's last 17 to 37 tokens among them, as in a short follow-up, they are read six a step by the graph recorded for a round, one launch in place of forty layers call by call; 0 is off. A request for the scores of its prompt is read as ever. The answer: last bits. |
| `RAM_PAUSE` | `256` | The keeper copies an expert to the cards in pieces of so many KiB. While a layer waits for the processor none begins but for what RAM_PIECES and RAM_HURRY allow: the copy and the waiting layer need the same way to memory. The answer: last bits, through which experts lie on the cards. |
| `RAM_PIECES` | `3,60` | N,US: so many pieces of a copy (RAM_PAUSE) are under way at once, and in the first so many microseconds of a layer's wait one more may still begin. The answer: last bits, through which experts lie on the cards. |
| `RAM_PROMPT_ROOM` | `1` | A prompt's tensors lie in the last places of the pool of experts while it is read. The answer: last bits, through which experts lie on the cards. |
| `RAM_QUARTERS` | `1` | Each card holds the quarter of wq_a and wkv that a round reads; prompts put the whole together over NVLink. The answer: the same. |
| `RAM_READ_AHEAD` | `wq_b=3@5,wo_a=4@5` | Writing: while a kernel runs, spare blocks of it read the first MiB of the matrix that the next kernel needs into the card's cache: NAME=MiB@microseconds behind the start. The answer: the same. |
| `RAM_ROUND_GRAPHS` | `1` | One recorded graph for each of the three chats, for a whole round of six rows. The seldom steps of fewer rows run without one, and what their graphs held on every card holds experts. The answer: the same. |
| `RAM_RUN_AHEAD` | `1` | In a prompt step of 9 to 2,047 rows the host names the last position itself; it does not wait for the card in every index layer. The answer: the same. |
| `RAM_SHARE` | `learn` | The cards compute a part of every missing expert themselves, from bytes they read over PCIe, while the processor computes the rest. `learn`: the program measures who waits for whom and sets the part. The answer: last bits. |
| `RAM_SPARE_MIB` | `128` | At the end of the start the pool of experts takes all card memory below VLLM_V41_CARD_LIMIT_MIB but so many MiB. The answer: last bits, through which experts lie on the cards. |
| `RAM_SWEEP` | `8` | Prompts: a long read takes up to so many chunks of 4,092 rows in one step, layer by layer, so that a missing expert crosses PCIe once for all of them and not once a chunk; 0 is off. The answer: last bits, through which experts lie on the cards. |
| `RAM_TIDY_GRAPH` | `1` | Takes the edges out of a round's recorded graph whose order its other edges give already. They come from streams that are used again, and CUDA starts every launch beside such an edge later. Needs one graph a round (not VLLM_V41_RAM_MISS=fetch). The answer: the same. |
| `RAM_TURNS` | `1` | Prompts: the processor also computes the missing experts that few rows ask for, while those that many rows ask for come over PCIe. The answer: last bits. |

## The process

| Switch | Value | What it does |
|---|---|---|
| `CUDA_DEVICE_MAX_CONNECTIONS` | `32` | A process has so many queues to its card (CUDA's own: 8), so that a launch that waits for the processor's answer holds up nothing that runs beside it. The answer: the same. |
| `CUDA_DEVICE_ORDER` | `PCI_BUS_ID` | Card numbers follow the PCI bus, as nvidia-smi shows them. |
| `NCCL_BUFFSIZE` | `2097152` | Size of NCCL's buffers in bytes. NCCL is not started here (BOARD), so this does nothing; it counts with BOARD=0 or `check` only. The answer: the same. |
| `NCCL_LL128_BUFFSIZE` | `1228800` | The same for NCCL's other way to send. The answer: the same. |
| `NCCL_P2P_LEVEL` | `PXB` | NCCL copies straight between two cards only over NVLink or below one PCIe switch. |
| `TM_GEMM_TUNE` | `max_splits=1` | TurboMind's dense multiply does not cut a multiply into parts by its row count, so that the same rows give the same bits. |
| `OMP_NUM_THREADS` | `1` | One thread for each worker's own arithmetic; the processor's cores belong to the experts. |
| `OPENBLAS_NUM_THREADS` | `1` | The same for OpenBLAS. |
| `TOKENIZERS_PARALLELISM` | `false` | The tokenizer starts no threads of its own. |
| `HF_HUB_OFFLINE` | `1` | Nothing is looked up at Hugging Face; the model lies in MODEL_DIR. |
| `VLLM_NO_USAGE_STATS` | `1` | vLLM sends no usage statistics. |
| `VLLM_WORKER_MULTIPROC_METHOD` | `spawn` | Use dedicated multiprocess context for workers. Both spawn and fork work |
| `VLLM_USE_V2_MODEL_RUNNER` | `1` | The newer of vLLM's two model runners; the V4.1 path needs it. |
| `VLLM_WEIGHT_LOAD_MAX_SPLIT_SCOPE` | `0` | Temporarily set the CUDA allocator max_split_size_mb to 20 during model loading, preserving the other allocator options. Disabled by default with expandable_segments:True, enabled otherwise. Set 0 or 1 to override. Does not change SM70 warmup scoping. |
| `VLLM_SM70_MOE_ADD_ALLREDUCE` | `1` | The shared expert's output is added to the routed ones' in the launch that sums over the four cards. |
| `VLLM_SM70_TP4_PUSH_ALLREDUCE_SMALL_MESSAGES` | `1` | In recorded graphs FP16 sums over the four cards of up to 80 KiB (eight rows) go through the kernel that writes into the other cards' memory too, if their size is a multiple of 16 bytes. |
| `WORKER_CORE` | `1` | Keep each worker's launching thread on a processor core of its own. The answer: the same. |
| `THREAD_STACK` | `168` | Bytes of stack a thread that a worker's CUDA context starts with (CUDA's own: 1,024, 160 MiB of a V100). CUDA raises it by itself for a program that needs more. Under 832 only where no step runs NCCL. Unset: untouched. The answer: the same. |
| `FORMS` | `1` | Every form of a Triton program that a request ever asked for, and their combinations, are compiled when a worker starts, not in the middle of the turn that needs them first (triton_utils/v41_forms.py). The same programs. The answer: the same. |
| `TC_BEHIND` | `1` | The host does not wait for its card when it reads the counters of VLLM_V41_INDEX_TC; a later indexer call prints them (vllm/models/deepseek_v41/index_tiled.py). The answer: the same. |
| `PP_CONTROL_AHEAD` | `0` | Submit the lean PP control record before the local forward. |

## Text in and out

| Switch | Value | What it does |
|---|---|---|
| `ENCODING_1214` | `1` | DeepSeek-V4.1-Flash-1214 prompt tokenization: control ids only where the chat template writes them; the same spellings in user or tool text are encoded as plain text. |
| `ENCODE_THREADS` | `8` | Encode the long texts of a DeepSeek-V4.1-Flash-1214 chat in pieces cut where a line starts with a letter, by this many threads (encode_pieces.py); 0 is off. Same token ids. |
| `FRONT_LEAN` | `1` | Render a DeepSeek-V4.1-Flash-1214 chat with one copy of its text and find its cached tokens without searching the whole text of every other cached chat (encoding_1214_lean.py, prefix_token_cache.py). Same text, same token ids. |
| `KEPT_CHAT` | `1` | Keep what the web server made of each message of the last chats, so that a chat's next request on /v1/messages reads, checks, converts, parses and renders its new messages only (entrypoints/kept_chat.py, encoding_1214_kept.py). The engine gets the same request. Needs VLLM_V41_FRONT_LEAN and VLLM_V41_ENCODING_1214. The answer: the same. |
| `IDS_ONCE` | `1` | On top of VLLM_V41_TOKEN_I32: the token cache keeps the list it handed out, and the engine core reads a request's prompt and answer from their int32 row, so a turn no longer builds five lists of its whole chat (v1/token_i32.py). The same ids. The answer: the same. |
| `TOKEN_I32` | `1` | Carry a prompt's token ids as one int32 array from the API server to the workers and reuse a returning chat's block hashes (vllm/v1/token_i32.py). |
| `BLOCKS_I32` | `1` | A new request's cache block numbers go to the workers as int32 arrays, not as lists of numbers: one for every 16 tokens of a chat, nearly all of them the null block. The same numbers. The answer: the same. |
| `DETOK_TAIL` | `1` | Prime the fast detokenizer's DecodeStream with a short prompt tail instead of the whole prompt (vllm#67153 and Jozkah's #1824, [CREDITS.md](../CREDITS.md)). |
| `NON_BOS_GUARD` | `1` | Close the begin-of-text token's experts to every other token. Changes answers. |

## Chats: three at once, what is kept of them, whose turn it is

| Switch | Value | What it does |
|---|---|---|
| `MULTI_SEQ` | `1` | DS-V4.1, synchronous scheduling, PP 1 or 2: 1 = admit max_num_seqs 1..3. Each engine step schedules one request (with PP2 the batch queue then runs request B on stage 1 while request A is on stage 2), every running request keeps its own V4.1 per-sequence state slot (window rings, packed-KV hot/index/host rows, ratio-2 and Engram hash state, stage commit) and its own CUDA graphs. 0 (default) keeps max_num_seqs=1. |
| `MULTI_SEQ_DECODE_TURNS` | `16` | DS-V4.1 VLLM_V41_MULTI_SEQ=1, prefill beside decoders: a full prefill step (a new request's first step or a running request's prefill chunk at the token budget, or at the chunk cap while it applies) gives every running request that is decoding this many steps before the next prefill step; a shorter one gives pro rata (fractions carry over). 1 = alternate. Larger values keep a decoding stream moving while another request prefills a long prompt, at the cost of that prompt's time to first token. |
| `MULTI_SEQ_PREFILL_BURST` | `1` | DS-V4.1 VLLM_V41_MULTI_SEQ=1, prefill beside decoders: a running request's prefill may take up to this many steps in a row before the decoding requests get the steps it owes them. With PP2, 2 lets two chunks of a long prompt overlap across the two stages. |
| `MULTI_SEQ_PREFILL_CHUNK` | `0` | DS-V4.1 VLLM_V41_MULTI_SEQ=1, prefill beside decoders: while another running request is decoding, a prefill step schedules at most this many tokens. 0 (default) = the full max_num_batched_tokens: on SM70 each prefill step pays a large fixed cost (yangzhuxinyzx's #1295, [CREDITS.md](../CREDITS.md)), so small chunks lower prefill speed. |
| `MULTI_SEQ_PROMPT_END_HOLD` | `128` | A chat whose prompt has just been read writes so many tokens before another long read goes on. |
| `MULTI_SEQ_SINGLE_PREFILL_BUDGET` | `1` | DS-V4.1 admitted MULTI_SEQ adapter only: reserve draft slots for its one request per prefill forward, preserving single-request prefill chunk geometry at resident capacities 1..4. Default 0 retains capacity-scaled reservation. Invalid opt-in is an error. |
| `READ_FEWEST` | `1` | Of several V4.1 prompts being read, read the one with the fewest rows left to its end first. |
| `PACKED_KV` | `1` | DS-V4.1: lossless packed FP4 KV (compressed latents in shared host memory plus a GPU hot ring, packed index keys on the GPU); enables contexts up to 512K. |
| `KV_DIRECT_SCRATCH` | `1` | A prompt's packed keys and values are written straight to host memory, without a second buffer. |
| `KV_HOT_POSITIONS` | `524288` | DS-V4.1 packed KV: positions kept in the per-GPU hot ring of compressed latents. |
| `KV_PAGES` | `1` | A chat's keys and values take card memory page by page as it grows, not for its longest length at once. |
| `WINDOW_RING` | `1` | DS-V4.1: keep sliding-window latents of target layers >= 1 in private 256-row rings instead of full-length paged KV. |
| `RESTING_CHAT` | `1` | Keep in the window pool the blocks a resting V4.1 chat's next turn starts from. The answer: the same. |
| `RINGS_BESIDE` | `1` | Copy a prompt's window rings to host memory beside the head, the drafts and the hand-off instead of before them. |
| `SESSION_PREFIX` | `1` | DS-V4.1: same-session prefix caching (scheduler admits hits that continue the last executed sequence; the worker rewinds Engram/C2 state). |
| `SNAPSHOT_HIT` | `1` | A chat that comes back after another one starts from its saved place instead of being read again. |
| `SYSTEM_IN_PLACE` | `1` | Anthropic API: a system message in the middle of a chat keeps its place, so that the text before it stays the same. |
| `PREFIX_RAM` | `1` | The cache of tokenized prompts lies in memory only, not on the drive. |
| `PREFIX_TOKEN_CACHE` | `1` | Of a chat that goes on, only the new text is tokenized. |
| `SKIP_KEYS` | `1` | Let the last attention of a V4.1 prompt chunk a stage stops early on write its rows and keys only. The answer: the same. |

## The drafter's guesses and their check

| Switch | Value | What it does |
|---|---|---|
| `COUPLED_DRAFTS` | `1` | The drafter draws its guesses with the random numbers that the model will use for the same places of the text, and the check draws them again, so that more guesses are kept. The text's own probabilities stay exact. |
| `COUPLED_DRAFT_TEMP` | `0.7` | The drafter draws these guesses at so much of the request's temperature. |
| `COUPLED_LOCAL` | `1` | Requests with a temperature and no other sampling setting are checked on the four parts of the vocabulary where they lie, without gathering all scores; other settings take the gathered way. |
| `COUPLED_SHARD` | `1` | The guesses of a round with one request are drawn from the four parts of the vocabulary too, in a recorded graph; needs MARKOV_SHARD. |
| `MAX_COUPLING` | `1` | Keep a sampled draft with chance sum min(p, q) instead of when two draws with one noise agree. |
| `MARKOV_SHARD` | `1` | For a request that takes the likeliest word each time: its guesses too are scored on the four parts of the vocabulary, in a recorded graph. |
| `DRAFT_MP_SHARD` | `1` | The drafter's first projection is split over the four cards. |
| `DRAFT_CHAIN` | `1` | Run the V4.1 drafter's three layers on their own SM70 kernels. |
| `DRAFT_TOKENS` | `1` | Take the V4.1 drafter's five picks in one launch. |
| `DRAFT_GEMV2` | `1` | The drafter's block-scaled FP8 multiply, unrolled; the same bits. |
| `DRAFT_SLIM5` | `1` | The V4.1 drafter's matrices, router and window attention in small programs, same bytes (csrc/v41draft5). Needs VLLM_V41_DRAFT_CHAIN. The answer: the same. |
| `DRAFT_SETTLE5` | `1` | Between two halves of a layer of the drafter one launch in place of two (vllm/models/deepseek_v41/draft_chain.py, csrc/v41settle5); needs VLLM_V41_DRAFT_CHAIN. The answer: guesses only. |
| `DRAFT_ATTEND5` | `1` | The attention of a layer of the drafter in one launch in place of seven (vllm/models/deepseek_v41/draft_chain.py, csrc/v41attend5); needs VLLM_V41_DRAFT_CHAIN. The answer: guesses only. |
| `DRAFT_DOWN5` | `1` | The end of the expert half of a layer of the drafter in one launch in place of three (vllm/models/deepseek_v41/draft_chain.py, csrc/v41down5); needs VLLM_V41_DRAFT_CHAIN. The answer: the same. |
| `COPY_GUESSES` | `8` | Four of a round's guesses are copied from the chat where at least this many tokens before them stood there already and the drafter's first guess agrees. 0: off. The answer: guesses only. |
| `BLOCK_CHECK` | `0.7` | Draft temperature of sampled rounds whose five drafts are judged together; needs VLLM_V41_MAX_COUPLING. 0: off. The answer: guesses only. |
| `DRAFT_CONTEXT_ROWS` | `1` | Compute only the prompt rows the V4.1 drafter can read, split over TP4. |
| `DRAFT_WINDOW_FIRST` | `1` | At a prompt's end compute the rows the first V4.1 drafts read, send the drafts, then the other rows. |
| `TAP_ROWS` | `1` | Of a V4.1 prompt chunk's three taps for the drafter keep only the rows the drafter reads (needs VLLM_V41_DRAFT_CONTEXT_ROWS=1). |
| `ACCEPT_SHARD` | `1` | Check a round's drafts from the four vocabulary shards in one launch. |
| `ACCEPT_TEMP` | `1` | The check of a round's drafts reads the temperature from card memory, not from the host; needs VLLM_V41_ACCEPT_SHARD. |
| `ONE_CHOICE` | `1` | A round that reports log-probabilities is checked from the four shards too; needs VLLM_V41_ACCEPT_SHARD. |
| `BOOKS6` | `1` | Between the choice of a round's tokens and the drafter one launch: the request's books, the drafter's inputs and its context keys (vllm/models/deepseek_v41/tail6.py); needs VLLM_V41_TAIL6 and VLLM_V41_ACCEPT_SHARD. The answer: the same. |
| `LIVE_ROWS` | `0.12` | Part of a round one verify row costs; drafts not worth it get no experts. 0: off. |

## Room on the cards

| Switch | Value | What it does |
|---|---|---|
| `VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD` | `48` | Up to so many rows, a round of eight chats, the shared experts compute beside the routed ones on a stream of their own. A prompt's rows stay on one stream: memory that two streams used comes back too late for its room. The answer: the same. |
| `EXL3_SUM_IN_PLACE` | `1` | Prompts: what the shared experts give is added into the routed ones' output, not into a third tensor; 36 MiB less for a chunk of 3,675 rows. The answer: the same. |
| `LET_GO` | `1` | Give a V4.1 prompt chunk's working tensors back at their last use, and make them no earlier than they are read. |
| `EMPTY_CACHE_TOKENS` | `8192` | DS-V4.1: empty the CUDA caching allocator before prefill passes of at least this many tokens (0 disables). |
| `START_ROWS` | `1024` | Rows of the engine's trial run at start; 0 = the longest step. Needs a fixed KV cache size. |
| `DRAFT_FEW_ROWS` | `1` | Size the V4.1 drafter's two row buffers for rounds and short steps instead of a whole prompt chunk. |
| `DRAFT_ONE_FORM` | `1` | Keep the V4.1 drafter's dense matrices only in the form its own kernels read (needs VLLM_V41_DRAFT_CHAIN=1). |
| `SLOT_GRAPHS_SHARE` | `1` | Capture every slot's rounds on one stream and into one graph pool, so that the slots share cuBLAS's workspace and the rounds' own memory. |
| `INDEX_ONE_BLOCK` | `1` | A prompt's index selection holds one block's scores at a time, the four cards' sum written back in place. |
| `ATTEND_IN_PLACE` | `1` | A prompt's attention writes its answer over the query and gives up its input once read (needs VLLM_V41_LET_GO=1). |
| `CALL_ROOMS` | `1` | A prompt step's rooms for unpacked and restored dense matrices only for the multiply that uses them; needs VLLM_V41_UNPACK16. The answer: the same. |
| `BOARD` | `1` | What no kernel of a round sends itself, the four cards trade through one kernel of ours and a box of 8 MiB a card. NCCL is not started: with the smaller stacks (THREAD_STACK) that leaves 428 MiB more of each card to the experts (MEASURED). `check` starts NCCL too and compares every call outside a round. The answer: last bits. |

## A round launched before the one before it is judged

| Switch | Value | What it does |
|---|---|---|
| `INPUTS_AHEAD` | `1` | Launch the next V4.1 decode round's inputs behind the round's result; not on the last of several stages. The answer: the same. |
| `ROUND_AHEAD` | `1` | The first of two stages, or the only one, launches a lone chat's next round behind its prepared inputs, before the round's step arrives. The answer: the same. |

## A round of writing, one to six rows

| Switch | Value | What it does |
|---|---|---|
| `SAME_BUFFER` | `1` | A per-chat table that did not change since the last step keeps its host buffer. The answer: the same. |
| `ATTN_CHAIN` | `1` | Writing: the attention's two multiplies by one kernel that gives cuBLAS's bytes. |
| `FUSE_ATTN_POST` | `1` | DS-V4.1 decode (1-8 tokens), bitwise: 1 = one launch after attention does the window ring insert, the inverse RoPE and the output FP8 QDQ (was three launches). 0 = the original kernels. |
| `FUSE_ATTN_PREP` | `1` | DS-V4.1 decode (1-6 tokens), bitwise: 1 = one launch after wq_b does the query RoPE and the window chain kv_norm, RoPE, FP8 QDQ (was four launches). 0 = the original kernels. |
| `KEYS_SHARE` | `1` | Writing: layers that read the same keys unpack them once. |
| `DMV_X` | `1` | DS-V4.1: M<=8 Q5_K/Q8_0 dense projections on the v41k dmv13_x kernel (same math and reduction order as dmv13 at the same warps/split: bit-identical), with the two wo_a O groups in one block-diagonal launch and a max-shared carveout. Needs a v41k build with dmv13_x; otherwise the dmv13 path stays. |
| `DOWN_ROWS` | `1` | DS-V4.1: split routed-expert down projections by output rows (no duplicated TP boundary blocks); needs the v41k peer gather. |
| `SUM2_PUSH_ANY` | `1` | Admit aligned FP16 sum2 messages up to 80 KiB to the existing push kernel on captured, fully connected SM70 TP4 communicators. |
| `ROUTE_FAST` | `1` | DS-V4.1 router floor (bit-equal routes): 1 = int32 ids and one packed max per pick. |
| `ROUTE_WARPS` | `4` | DS-V4.1 router floor (bit-equal routes): warps for VLLM_V41_ROUTE_FAST. |
| `INDEX_REDUCE` | `1` | DS-V4.1 indexer: decode index scores are reduced across the TP4 group over the live key prefix only, by a v41k IPC kernel (custom all-reduce 1-stage numerics, graph-safe), instead of a whole-store NCCL all-reduce. Needs TP4, a fully connected custom all-reduce and a v41k build with index_reduce_live. |
| `INDEX_TILED` | `1` | Writing: the scores of the sparse index with the keys held in registers. |
| `TOPK_SEG` | `1024` | Writing: width of the segments in which the best 512 keys are chosen. |
| `ATTN_HOT_DECODE` | `1` | Read selected decode keys directly from the fully resident hot ring. |
| `ATTN_POST_DECODE` | `1` | Fuse the inverse rotation and nearest-even output rounding for up to six rows. |
| `ATTN_PREP_DECODE` | `1` | Keep the KV norm and forward rotation in registers for up to six rows. |
| `ATTN_PV_DECODE` | `1` | Use the unrolled 640-key value product on 2 to 6 decode rows. |
| `ATTN_QK6` | `1` | Read four adjacent query-key tiles together at six decode rows. |
| `INDEX_SELECT` | `1` | Select the 512 decode keys by stable radix threshold on six-row scores. |
| `INDEX_SELECT_WIDE` | `1` | Use longer count tiles above 32K on six-row index selection. |
| `INDEX_TC` | `1` | Writing: the scores of the sparse index on the tensor cores; the same bits. |
| `STEP_ROPE` | `1` | Compute a V4.1 step's rotation angles once instead of in every layer. |
| `ENGRAM_QUICK` | `1` | Read a decode round's Engram rows without waking a thread pool. |
| `OPEN6` | `1` | Open a decode round and read its Engram rows on the first stage in five launches in place of some fifty. |
| `PREP_SIDE6` | `1` | Overlap six-row query preparation with the indexer. |
| `SCORE6` | `1` | Stage six query rows and prefetch packed keys in the guarded TC index scorer. |
| `SCORE_PUSH6` | `1` | Send six-row partial index scores to their TP4 owner during scoring. |
| `TILE_KV6` | `1` | Tile gathered keys for both six-row attention multiplies. |
| `GATE6` | `1` | Project six FP16 gate rows against BF16 weights with the deployed reduction order. |
| `HC6_FINISH` | `1` | Separate coefficient warps and collapse tiles in six-row transitions. |
| `HC6_PARTS` | `1` | Reuse three residual rows when forming fixed-order six-row transition partials. |
| `PUSH_HC6` | `1` | Join the SM70 TP4 push and six-row 1214 HC partials in the target graph. |
| `QB6` | `1` | Use row-wise input staging for six-row Q5 query expansion. |
| `QB6_XOR` | `1` | Steer activation writes across banks in the six-row q_b kernel. |
| `QKV6` | `1` | Fuse input staging for six-row Q8 query and KV projections. |
| `RETRY_GATE6` | `1` | Reuse BF16 gate operands and preserve the five exact partial sums. |
| `RETRY_QKV6` | `1` | Use the six-row Q8 projection with a bank-aligned activation tile. |
| `ROUTE6` | `1` | Recover the six selected unbiased scores together for six-row fast routing. |
| `SHARED6` | `1` | Use the two-split Q5_K shared gate and up path for six rows. |
| `WOA6` | `1` | Reduce both six-row wo_a splits in one block for each output tile. |
| `WOB6` | `1` | Pipeline six-row Q5 attention output loads and accumulation. |
| `WOB6_XOR` | `1` | Steer activation writes across banks in the six-row wo_b kernel. |
| `ATTEND6` | `1` | Six-row rounds: a layer's attention from rotated queries to rounded output in one launch. |
| `SLIM6` | `1` | Six-row rounds: the dense projections in a quarter of the program code, one program for three of them. |
| `SLIM_ATTEND6` | `1` | Six-row rounds: VLLM_V41_ATTEND6's launch in half the program code. |
| `SLIM_EXPERTS6` | `1` | Six-row rounds: the routed experts' two multiplies and the shared expert's first in little program code. |
| `SLIM_SETTLE6` | `1` | Six-row rounds: both halves of a layer, after the attention and after the experts, in one launch of one small program. |
| `GRAPH_OUTPUT` | `1` | Hand on the tensors a whole decode round's graph wrote, without copies into the buffers that all graph sizes share. The answer: the same. |
| `HIGH_BESIDE` | `1` | PREP_SIDE6 also in a layer that searches the index and stores no rows of its own: wq_b runs beside the search. Needs VLLM_V41_PREP_SIDE6, VLLM_V41_ASK6 and VLLM_V41_SEEK6. The answer: the same. |
| `MIX_BESIDE` | `1` | Make a layer's first hyper-connection coefficients beside its attention. Needs VLLM_V41_PUSH_HC6. The answer: the same. |
| `TAP_BESIDE` | `1` | Average a decode round's residual for the drafter beside the attention of the layer it is tapped at. Needs VLLM_V41_PUSH_HC6. The answer: the same. |
| `SPLIT_QKV6` | `1` | Six-row rounds: each of a stage's four cards computes a quarter of the query projection and sends it to the others, which norm it as it arrives. |
| `INDEX_OWN6` | `1` | Six-row rounds: in the index search each of a stage's four cards adds the scores of a quarter of the places, chooses among them and sends the others only those that can be among the best 512. |
| `SETTLE6` | `1` | Six-row rounds: one launch from the experts' routes to the next half of a layer. |
| `CHOOSE6` | `1` | Six-row rounds: the router's scores and each row's six experts in one launch in place of two. |
| `DOWN_Q5` | `1` | The shared expert's second matrix on the card as its file has it (Q5_K): six-row rounds multiply from the codes, other steps write the FP16 matrix out first. The answer: the same. |
| `DOWN_WIDE` | `1` | The shared expert's second multiply of a six-row round with 18 chains a sum in place of one; needs VLLM_V41_DOWN_Q5, moves the last bit. The answer: last bits. |
| `FEW_ROWS` | `1` | Multiply the FP16 matrices of a prompt step of few rows in tiles smaller than cuBLAS's, with its bytes. The answer: the same. |
| `ASK6` | `1` | Six-row rounds: what a layer asks of the index, its queries and their weights, in one launch in place of seven. The answer: the same. |
| `BEST6` | `1` | Six-row rounds: INDEX_OWN6 takes each row's best 512 places by one count of scores and a map of the places, for digits, counts and a sort. The answer: the same. |
| `KEYS6` | `1` | Six-row rounds: a source layer's compressed rows and index keys in two launches in place of eighteen; 10 MiB a two-token source on each card. The answer: the same. |
| `LATE6` | `1` | Six-row rounds: a half's settle ends with the next half's input; its coefficients are made by a block of the launch behind it. The answer: the same. |
| `LEAN6` | `1` | Six-row rounds: wq_b, wo_a, wo_b and the shared expert's first multiply with a third less work a weight. The answer: the same. |
| `NEAR6` | `1` | Six-row rounds: the attention of a layer that picks no keys (layers 0 and 1), from what wq_b and wkv wrote, in one launch for seven. The answer: the same. |
| `QUICK6` | `1` | Six-row rounds: TURN_ATTEND6's launch by a program that keeps the tensor cores busier; the same places and bytes. The answer: the same. |
| `SEEK6` | `1` | Six-row rounds: INDEX_OWN6 scores the places with the keys as the rows of the multiply and the heads in registers, for heads and keys in shared memory. The answer: the same. |
| `TAIL6` | `1` | A round's draft context keys and the draft rows' embedding in one launch each (vllm/models/deepseek_v41/tail6.py); needs VLLM_V41_DRAFT_CHAIN. The answer: the same. |
| `TURN_ATTEND6` | `1` | Six-row rounds: the attention turns its queries and makes the rows' own window keys, for which a launch ran before it. The answer: the same. |
| `UNIT6` | `1` | Six-row rounds: the router's launch has one block a card unit, each with a fifth of the rows, and a block of its own that chooses. The answer: the same. |
| `WIDE6` | `1` | The split query projection of a six-row round with eight chains a sum in place of four; needs VLLM_V41_SPLIT_QKV6, moves the last bit of a query. The answer: last bits. |

## Reading a prompt

| Switch | Value | What it does |
|---|---|---|
| `PREFILL_FUSED_ATTN` | `1` | Prompts: a layer's attention in one kernel. |
| `PREFILL_FUSED_MODE` | `3` | Which arithmetic that kernel uses; 3 is FP16 on the tensor cores. |
| `PREFILL_SCRATCH_REUSE` | `1` | Prompts: turning the attention's output back, and its rounding, write into the memory of the step before as soon as that has been read. |
| `PREFILL_SKIP_ROWS` | `3072` | DS-V4.1 prefill: K > 0 skips the layers after the last KV source (21-39) in prefill steps that end at least K rows before the end of every scheduled prompt; layer 20's attention still writes its KV. 0 = off; 1..2559 is refused (cone of 20 window reaches); 3072 recommended. See vllm/models/deepseek_v41/prefill_skip.py. |
| `PREFILL_WOA_BATCHED` | `1` | The same as WO_A_BATCHED_4K for chunks of 8,188 rows, which this build does not make: its chunks have 4,092. |
| `LAST_ROWS` | `512+cone` | Near a prompt's end the layers behind the last one that stores keys run on fewer rows: cone (every row that is read later), a number of rows from 128 (they see no row before these) or both (512+cone); 0 is off. A request for the scores of its prompt runs without it. With a number the answer has other numbers behind it: layers 21 to 39 see nothing before these rows, as DeepSeek does with the last 128 ([technical report](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf), section 3.2.2). |
| `PROMPT_KEYS` | `1` | The drafter's keys of a prompt's last rows from the matrix VLLM_V41_TAIL6 merges, by cuBLAS, and the FP8 projections given back (vllm/models/deepseek_v41/prompt_keys.py); needs VLLM_V41_TAIL6 and VLLM_V41_DRAFT_CONTEXT_ROWS. The answer: guesses only. |
| `PROMPT_UNPACK` | `1` | Unpack a prompt step's wq_b and wo_b to FP16 for one multiply where none is kept ready. |
| `ENGRAM_ASK_BESIDE` | `1` | Copy a prompt step's Engram ids to the reader on a stream of their own. Needs VLLM_V41_ENGRAM_DMA. The answer: the same. |
| `ENGRAM_BESIDE` | `1` | Look up and project a decode round's Engram rows beside the layers before them. Needs VLLM_V41_OPEN6. The answer: the same. |
| `ENGRAM_DMA` | `1` | Copy contiguous prompt Engram requests on the current stream. |
| `ENGRAM_DOOR` | `1` | Let one block wait for a round's Engram rows beside the layers, in front of the launch that takes them. Needs VLLM_V41_ENGRAM_BESIDE. The answer: the same. |
| `ENGRAM_GATHER_ROWS` | `1024` | Prompts: the rows of the Engram part are gathered in blocks of so many, so that the two gathered tensors take 100 MiB at most; 0 gathers all at once. Nothing to do here: from 768 rows on the cards share a prompt's rows (EDGE_ROWS), and a shorter step fits one block. |
| `ENGRAM_MAPPED` | `1` | Copy Engram rows from a mapping of the tables' file instead of reading each by a call. Needs VLLM_V41_ENGRAM_QUICK. The answer: the same. |
| `ENGRAM_QUARTER` | `1` | Each card fetches a quarter of a prompt step's packed Engram rows from host memory; the board's links join them. The answer: the same. |
| `ENGRAM_UNPACK` | `1` | Read and expand each packed MXFP4 Engram prompt row once on SM70. |
| `ATTN_BANKS` | `1` | Interleave packed stores and preload keys on wide 16-head V100 attention passes. |
| `ATTN_HOT_TAIL` | `1` | Gather incomplete packed prefill passes as aligned row stripes. |
| `ATTN_LANE` | `1` | A prompt step's packed attention in two launches a slice, one key a lane; the value: a slice's rows in 1,024. |
| `ATTN_LAST60` | `1` | Process the final 60 rows in the last slice of 4092-row packed prefill attention. |
| `ATTN_PACKED_PREFILL` | `1` | Unpack 512 compressed attention keys with byte permutations on whole mode 3 passes. |
| `ATTN_POST_PREFILL` | `1` | Compute the inverse rotation and nearest-even rounding in place during prefill. |
| `ATTN_PREFILL_IDS` | `1` | Compute window indices, packed indices and unused masks in one pass. |
| `ATTN_WARP_PASS` | `1` | Keep query-key fragments in lane order and prefetch packed row indices on wide attention passes. |
| `C2_ROWS` | `1` | Split 4092-row FP32 compressor projections across TP4. |
| `INDEX_BLOCKS` | `1` | The index layers after layer 20 search only the 2,048 blocks of eight places that layer 20 chose for the same token, as DeepSeek's own model does (vllm/models/deepseek_v41/index_blocks.py); needs VLLM_V41_INDEX_OWN6 and VLLM_V41_INDEX_PUSH. The answer: in long texts, for the later layers read other places than without it. |
| `INDEX_FUSE` | `ilp4` | Prompts: the scores of the sparse index in one kernel; the value names the order of its sum. |
| `INDEX_LONG` | `1` | VLLM_V41_INDEX_PUSH past 131,072 keys, where NCCL adds. |
| `INDEX_PACKED` | `1` | Prompt index scores from the packed keys, without an FP16 copy of them. The answer: the same. |
| `INDEX_PLACE` | `1` | A prompt step's index search dealt by place: the four cards exchange their questions, each scores a quarter of the keys with all 32 heads and writes the finished scores to the card that picks (vllm/model_executor/kernels/v41_index_place.py); needs VLLM_V41_INDEX_LONG and VLLM_V41_INDEX_PACKED. check: today's sum of every block beside it. The answer: the same. |
| `INDEX_PUSH` | `1` | Send prompt index scores to the TP4 card that selects from them. |
| `INDEX_ROWS` | `1` | Select prompt indices on separate TP4 rows after reducing scores. |
| `INDEX_SPARSE` | `1` | Pair score reads and skip empty groups in the stable 512-key prefill selector. |
| `INDEX_TILE_MB` | `32` | DS-V4.1 indexer: FP16 score budget per query tile in MiB. |
| `INDEX_TWO` | `1` | Prompt index scores by sixteen rows a read of the keys, in whole tiles from 32,769 keys on. The answer: the same. |
| `INDEX_WARP` | `1` | End each wide prefill selection segment at its last admitted key. |
| `SCORE_PAIRS` | `1` | Store adjacent ilp4 prefill scores together on even-width tiles. |
| `SCORE_PREFILL` | `1` | Score wide prefill tiles in eight-query blocks using ilp4 head sums. |
| `GATE_ROWS` | `1` | Split wide prompt target router projections across TP4. |
| `HC_FOLD` | `1` | Fold the coefficient sums of eight V4.1 prompt rows together. |
| `HC_PREFILL_MIX` | `1` | Normalize wide transition coefficients with one warp per row. |
| `HC_PREFILL_PROJECT` | `1` | Project mHC coefficients in fixed-order row tiles on SM70. |
| `HC_ROWS` | `1` | Split wide prompt mHC transitions across TP4. |
| `QKV_BLAS` | `1` | Multiply a prompt step's wq_a and wkv as one FP16 matrix through cuBLAS, on a card's own quarter of the rows. |
| `QKV_ROWS` | `1` | Split 4092-row Q8 query and window projections across TP4. |
| `WO_A_BATCHED_4K` | `1` | Prompts of whole chunks: the attention's first output multiply for all groups in one launch. |
| `WO_A_BLAS` | `1` | Multiply wo_a in FP16 at every row count of a prompt step above 64, as full chunks do. |
| `WO_A_OWN` | `1` | In a prompt step multiply each O group by its own columns of wo_a alone. |
| `WO_A_PLACE` | `1` | Multiply wo_a's groups where their rows and results lie, without copies around cuBLAS. The answer: the same. |
| `EDGE_ROWS` | `1` | Split a V4.1 stage's first mix, its Engrams and its hand-off across TP4 on prompts. |
| `HOST_ROWS` | `1` | Write a prompt chunk's packed V4.1 KV rows to host memory as whole rows. |
| `ROWS_EXCHANGE` | `1` | Bring each TP4 card only its rows of a prompt chunk's sums. |
| `ROWS_ONE` | `1` | A prompt step's index query rounded and its compressed rows packed by a warp a row. The answer: the same. |
| `NORM_ONE` | `1` | A prompt step's norms, and its window's norm, turn and rounding, in one launch each. |
| `NORM_ROWS` | `1` | Normalize and round a prompt's V4.1 query and window rows before their TP4 gathers. |
| `UNPACK16` | `1` | Unpack a prompt step's packed dense matrices to FP16 in one pass instead of two. |
| `TURN_GATE` | `1` | A prompt step's router and compressor multiplies (FP32) on each card for its own quarter of the rows, by cuBLAS programs that give the whole's bytes; the cards exchange the chosen experts (vllm/models/deepseek_v41/turn_gate.py). |
| `TURN_GATE_LEAN` | `1` | Beside VLLM_V41_TURN_GATE: the same words with fewer launches around the cards' exchange (the router writes into what travels; one copy orders all that arrived). The answer: the same. |
| `TURN_GATE_NEAR` | `1` | Beside VLLM_V41_TURN_GATE: a card multiplies its quarter of a turn's rows alone, at the row counts where that is no less exact than the whole; the last bits of these FP32 sums are another order's. The answer: last bits. |
| `TURN_ROWS` | `641` | From this many rows on a prompt step shorter than 4092 also splits its replicated projections among the four cards; 0 is off. |
| `WINDOW_LANE` | `1` | The attention of V4.1's layers without picked keys (0 and 1) in a prompt step as one launch, from the unturned query to the rounded answer (vllm/models/deepseek_v41/window_lane.py). The answer: the same. |
| `JOINED_BLAS` | `1` | Multiply the shared expert's gate and up in one FP16 matrix by a fixed cuBLAS program where torch.mm is not exact. |
| `JOINED_SWIGLU` | `1` | The shared expert's SwiGLU of a V4.1 prompt step on gate and up as their one multiply leaves them, without two copies. The answer: the same. |
| `SKIP_SPLIT` | `1` | Use the V4.1 row split and the prepared weights on prompt chunks a stage stops early on. |
| `OWN_INPUTS` | `1` | Leave out the TP4 gather of a prompt's V4.1 attention inputs in layers that read only their own rows. |

## Named by the scripts

`scripts/engine_env.sh` adds what lies in another place on every machine.

| Switch | What it names |
|---|---|
| `RAM_DIR`, `CARD_LIMIT_MIB` | the folder of the experts in memory and the limit of a card, from `config/settings.env` |
| `RAM_DRAFT_EXPERTS` | [`config/draft-experts.json`](../config/draft-experts.json): the 288 of the drafter's 384 experts that the cards keep. 82 public texts of four kinds (agents' tool work, reasoning, dialogue, plain text) used 287 of the 384, and all of these are among them; the others' memory holds experts of the model. The answer: guesses only. |
| `DENSE8` | `DeepSeek-V4.1-Flash-1214-dense8.safetensors` of the converted model: DeepSeek's own FP8 bytes of six matrices in every layer (`wq_b`, `wo_a` and `wo_b` of the attention, the three of the shared expert), which the cards multiply in place of the 5-bit ones in `dense.gguf`. What the switches above say of these six in Q5_K does nothing then: `DOWN_Q5`, `DOWN_WIDE`, `LEAN6`, `SHARED6`, `QB6`, `QB6_XOR`, `WOA6`, `WOB6`, `WOB6_XOR`, `PREFILL_WOA_BATCHED`, `PROMPT_UNPACK`, the `WO_A_...` ones, and what the `_BLAS` ones say of them. The answer: other numbers behind it, DeepSeek's own. |
| `VISION`, `VISION_CPUS` | `DeepSeek-V4.1-Flash-1214-vision.safetensors` of the converted model: the picture reader, which runs on the processor, and the processor threads it may use: one of every core, for the server's step waits until the picture is read (`scripts/cores.py`). Without the file the server takes text only. The answer to text: the same. |

Names without a prefix stand for `VLLM_V41_...`.
