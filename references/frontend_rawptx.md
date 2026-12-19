# Raw-PTX frontend (host code that embeds PTX)

`frontend/rawptx/` checks kernels that ship as PTX text inside their host code: the host
assembles the PTX with `ptxas` at first use (or hands it to the driver JIT), loads it with
the CUDA driver (`cuda.bindings.driver`, or a ctypes `libcuda`) and launches it with
`cuLaunchKernel(Ex)`, encoding its TMA descriptors with `cuTensorMapEncodeTiled`. It is a
host adapter like the TLX/Triton dump (`frontend_ttgir.md`) and the CuTe DSL dump
(`frontend_cute.md`): the real host code runs on CPU tensors, every launch it makes is
recorded as a LaunchRecord (`frontend/ptx/launch.py`), and the PTX the host would have
assembled goes through the PTX core (`frontend_ptx.md`) into the same P0, P0-6 and P1 KIRs,
Lean checks and `report.md` / `report.json` as the other frontends.

## Running a case

```
python3 -I scripts/lkv.py run CASE.json [--src SRC] [--out OUT] [--inputs a,b] [--jobs N]
```

A case with `"frontend": "rawptx"` runs the rawptx binary for the dump and for to_kir
(`buck2 run fbcode//lean_kernel_verify/frontend/rawptx:rawptx -- dump --case CASE --src SRC
--out OUT/frontend`, then `-- to_kir --dump-root OUT/frontend --case CASE --jobs N`; `--
exec SCRIPT.py` runs a script in the binary's environment); the rest of `run` is the same
as for the other frontends. Only the PTX translation exists (`--frontend legacy` is
refused). The report's target is the case's `arch` (`sm_100a`: sm_100, `sm_103a`: sm_103).

Outputs: `OUT/frontend/dump.json` (env, inputs, every launch, and the stand-ins' records:
ptxas runs, loaded modules, tensormap encodes, driver queries and the errors they
answered), one directory per launched PTX entry `OUT/frontend/k<i>_<entry>/` with a
TLX-format `dump.json`, the PTX as the host would assemble it (`<spec>.ptx`, its
`.target` as the host rewrote it), the KIRs and `report.json`. KIR locations are lines of
those PTX files (`k1__attn_fwd_ws/_attn_fwd_ws__847cfc0509.ptx:32502`); `report.md` shows
the line's text, and the `.loc` file:line in effect there when the PTX has `.loc`.

## Writing a case

A TLX case (`cases.md`) plus the device the PTX targets:

```json
{
  "name": "...", "description": "...", "frontend": "rawptx",
  "rev": "...", "src_root": "/tmp/lkv_src/...", "source": "<path of the host file>",
  "module": "<module of the entry>", "entry": "<function>",
  "arch": "sm_103a", "ptxas": "13.0.88", "num_sms": 4,
  "env": {"...": "..."}, "defaults": {"...": "..."},
  "inputs": [{"name": "...", "args": {"x": {"dtype": "bfloat16", "shape": [1000, 64]}}}],
  "intended_writes": {"<kernel>": {"out": "all"}, "*": {"...": "..."}}
}
```

* `module` / `entry`: the host function the case calls (a router with its implementation
  chosen through `defaults` or `env`, or the implementation module itself).
* `arch`: the compute capability the device reports (`sm_100a` -> 10.0, `sm_103a` ->
  10.3).
* `ptxas`: the version the stand-in ptxas reports (`--version`), normally the host's pin;
  `null`: no ptxas (`FileNotFoundError`, so the host takes its driver-JIT path). Without
  the key the first ptxas run fails the dump.
* `driver_version` (default 13000) answers `cuDriverGetVersion`; `family`
  (`{entry or prefix: "ttgir" | "cute"}`) overrides the PTX family (below).
* Per-kernel keys, each either one value or a map from PTX entry (full name, a unique
  prefix of it, or `"*"`) to value, at case level or per input: `intended_writes`,
  `tensors`, `work`, `metadata_contents`, `elision_flags`, `protocols`, `gsync`,
  `sync_tensors`, `claims`, `relay_channels`, `clc_schedules`, `max_iters`.
  `analyze: [entry prefixes]` restricts the KIR translation to those kernels.
* `work` anchors are load anchors on PTX lines only: `{"field": [{"load": "<tensor>",
  "where": "<text of the PTX line, or <spec>.ptx:<line>>"}]}`.
* `recorded` (case level): the path of a GPU recording (`recorded.json`, relative to the
  case file) whose contents replace stale ones ("Recordings" below).
* `regions` (case level): `{"<tensor>": [{"name", "lo", "hi", "dtype"}, ...]}`, byte ranges
  `[lo, hi)` from the tensor's data pointer into which the host lays out data of its own
  kind, e.g. one scratch buffer holding counts, prefix sums and records ("Regions" below).

### Parameter names

Tensor names are the host's: a case argument by its name, any other tensor by the
outermost host frame variable that holds it when its `data_ptr()` is first read: a
variable, else a list or tuple element `name_k`, a dict value `name_key` or an attribute
`name_attr`, else a `for` loop or comprehension target (bytecode: the store after a
FOR_ITER; such a variable names one tensor after another), else `t<line>` (the line of
that read). Names are unique per launch (a second tensor that would take a name gets its
next candidate, else `name_2`); the same name may name different tensors in two launches
(two host calls). The launches of one compiled variant are given the first launch's names
by parameter position (a forward and its recompute pass may hold the same tensors in
variables of other names). `dump.json` lists the names of every launch.

## Trust base

The host code runs as exported, in the rawptx binary (cuda-python, torch, Triton for its
bundled `ptxas` and `cuobjdump`). Around it:

1. **Environment** (`frontend/ttgir/host_env.py`): the variables the exported sources read
   come from the case's `env` only. `HOME` and `TMPDIR` point into `OUT/frontend/host_fs/`,
   so host file caches (assembled cubins under `~/.cache`) start empty and stay in the dump.
2. **Device and placement** (the TLX dump's `gpu_free.install`): `torch.cuda.*` device
   queries for the case's `arch` and `num_sms`, CUDA tensors on the CPU (CudaOnCpu), host
   reads of device data tracked (`frontend/ttgir/host_reads.py`; `host.py` adds the
   `data_ptr()` reads that name pointers). Also: `torch.cuda.init` is a no-op,
   `is_current_stream_capturing` False, `get_device_name` raises (give the host's GPU type
   in the case's `env`), `torch._C._cuda_getCurrentRawStream(0)` 0.
3. **Driver** (`driver.py`): one model of the device behind both bindings.
   * `cuda.bindings.driver`: its types, enums and structs are the real ones; every `cu*`
     function is replaced by a stub that fails the dump (`Unmodeled`), and the modeled
     ones by the model: `cuInit`, `cuDriverGetVersion`, `cuDeviceGet(Count)`,
     `cuDeviceGetAttribute`, `cuDevicePrimaryCtxRetain`, `cuCtx{Get,Set,Push,Pop}Current`,
     `cuCtxGetDevice`, `cuModuleLoadData`, `cuModuleGetFunction`,
     `cuFunc{Get,Set}Attribute`, `cuFuncSetCacheConfig`, `cuLaunchKernel(Ex)`,
     `cuTensorMapEncodeTiled`, `cuTensorMapReplaceAddress`,
     `cuOccupancyMaxActiveClusters`, `cuOccupancyMaxActiveBlocksPerMultiprocessor`,
     `cuOccupancyAvailableDynamicSMemPerBlock`, `cuThreadExchangeStreamCaptureMode`,
     `cuStreamIsCapturing`, `cuGetErrorName/String`. Returns are the bindings' tuples.
   * ctypes `libcuda` (`CDLL("libcuda.so[.1]")`, `cdll.LoadLibrary`): a stand-in whose
     functions are real ctypes function pointers to callbacks with cuda.h's prototypes, so
     the host's own `argtypes`/`restype` marshal as against the real library; the
     functions above (with `_v2` context names); any other name fails the dump. An
     exception inside a callback returns `CUDA_ERROR_UNKNOWN` to the host and fails the
     dump after the call.
   * Answers are what the real driver gives for that device, else the dump fails:
     compute capability from `arch`, `num_sms` SMs, 232448 bytes opt-in shared memory per
     block (233472 per SM), 1024 threads, warp 32 (other device attributes fail the dump);
     `CU_FUNC_ATTRIBUTE_*` ids at or past `CU_FUNC_ATTRIBUTE_MAX` (16 in CUDA 13.0) answer
     `CUDA_ERROR_INVALID_VALUE`, as the 13.0 driver; static shared memory is 0 for PTX
     without `.shared` variables, else measured on a cubin the binary's own ptxas makes;
     launches are validated (grid, block and `.reqntid`, dynamic shared memory against the
     function's limit and 232448 in all, cluster dims against `.reqnctapercluster`, more
     than 8 CTAs only with `NON_PORTABLE_CLUSTER_SIZE_ALLOWED`, grid divisible by the
     cluster) with the driver's error codes; occupancy from `occupancy.LIMITS` with the
     registers `cuobjdump` reports for the local ptxas's cubin.
   * Tensormaps are real 128-byte CUtensorMaps (`tmap.py`, the layout `launch.py`
     decodes), checked against cuda.h's documented requirements first
     (`frontend/ttgir/tensormaps.py`), as the TLX dump does; `cuTensorMapReplaceAddress`
     rewrites the address after its alignment check.
4. **ptxas** (`ptxas.py`): `subprocess.Popen` (so `run`, `check_output`, `call`) answers
   commands whose program is a `ptxas*`: `--version` with the case's version; an assembly
   (the whole command line of `ptxas --help`: options with a separate or attached value,
   also `-dlcm`/`-dscm`/`-flcm`/`-fscm`; `--options-file` expanded; `--input-as-string`;
   `--entry` recorded; `-c`/`-ewp`, which make no loadable cubin, fail the dump) records
   the exact PTX the host wrote (its `.target` rewrite included), the flags and
   `--gpu-name`, and writes a stand-in cubin (`driver.make_cubin`: a marker, the record,
   the PTX), which `cuModuleLoadData` maps back to that PTX, also when the host reads it
   back from its cache. Any other subprocess, `os.system` and `os.popen` fail the dump. A
   PTX text image (driver JIT) loads with ptxas version unknown; a real cubin or fatbin
   fails the dump (its PTX is unknown).

## From launches to KIRs

* **LaunchRecord** (`host.complete`): entry, grid, block, cluster (launch attribute, else
  `.reqnctapercluster`), dynamic shared memory, attributes (PDL, cooperative, preferred
  cluster, scheduling policy), and every parameter by the PTX `.entry` list: pointers,
  scalars (value: the parameter's bytes, which an input gives its KIR param as the signed
  value of the param's width whatever the PTX type, a float parameter's IEEE bits:
  `frontend_ptx.md`, "Launch records"), tensormaps (decoded fields, the encode call that
  made them, the tensor at their global address) and aggregates (fields at the offsets
  the kernel reads with `ld.param`; an 8-byte field holding a tensor address is a pointer
  field). A pointer is named by the tensor whose storage holds the address, among all
  tensors the host call created or received (case arguments, outputs, workspaces, views):
  first an exact `data_ptr()` the host read (the largest such tensor), then an address
  inside a tensor whose `data_ptr()` was read (with its element offset: `param<i>.off`),
  then any live tensor's storage; an address in none is a scalar (`declared_ptr`).
  Triton's two trailing scratch pointers are marked (global scratch: in-kernel
  descriptors). Integer tensor contents are recorded as the other dumps record them.
* **Regions** (`dump.split_regions`): a pointer parameter or pointer field into a tensor the
  case's `regions` lays out points at the region holding its byte offset, as the tensor
  `<tensor>_<name>` (its element offset in the region's elements). A region is an
  allocation of its own: a 1-D tensor of its dtype over bytes `[lo, hi)` (its contents
  recorded as any snapshot's), so P0-1 checks every access through such a pointer against
  its region, two regions never share storage, and a region is named in `intended_writes`,
  `sync_tensors` and the other per-tensor keys like any tensor. Its data come from where
  its tensor's may: an earlier launch's write of any region of the storage makes every
  region of it stale (`dump.write`'s write sets name the region's tensor storage). The
  dump fails for a pointer into the tensor outside every region, at an offset inside one
  that is not at an element, a tensormap over it, regions that overlap or are not whole
  elements of their dtype, and a region that ends past the storage.
* **Per-kernel TLX-format dumps** (one spec per distinct PTX of an entry), with write sets
  (`translate.writes`) and stale-data records.
* **Translation** (`assemble.py`): `frontend/ttgir/to_kir.translate_all` with rawptx's
  `build_ptx` / `build_nb` (the TTGIR ones' assembly, `_document`, `_input`, the extent,
  metadata and location checks). The PTX family picks the core's policy: `ttgir` for LLVM
  NVPTX (Triton/TLX) PTX (also stripped PTX ending with Triton's scratch pointers), `cute`
  for NVVM PTX; then rawptx's overrides: locations are PTX lines (`loc_mode` `ptx_line`),
  barriers named by offset (split by their dynamic uses when the PTX has no `.loc`), host
  tensormaps by their decoded bytes (`tma` `footprint`, `desc_names` `tma`: a TMA load is
  also a footprint gload of its base, a store a gstore). A TMA or bulk load issued by one
  lane in each of several warps is one event per issuing thread (the TLX dump merges such
  copies into the descriptor's TTGIR block, which PTX does not carry). `data_pred_ok` and
  the metadata flattening are the TTGIR to_kir's. A recorded integer view (row-major, at a
  storage offset) is an allocation of its own (storage offset 0, its storage the bytes of
  its elements): its recorded contents are its elements in index order, the element
  offsets a load computes from the pointer the host passed, so metadata loads of it are
  exact; an access outside its elements is outside the tensor.
* **Write sets** (stale data): `translate.writes` of each launch's PTX with the plain
  tensors of `translate.plain_tensors` and the launch's floating-point tensors (a 64-bit
  value loaded from one is no pointer); unknown (any argument written) otherwise. After
  the translation, a launch whose spec has a P0 KIR writes exactly that KIR's output tensors
  and its scratch (`assemble.kir_writes`: every global write of a translated kernel is a
  KIR event on a named tensor, a TMA store a gstore of its base; `tensormap.cp_fenceproxy`
  writes the scratch with no event). The stale entries naming another argument or an
  address hint of such a launch are dropped from every later launch and host read
  (`assemble.refine_stale`), and each kernel whose entries changed is translated again,
  until nothing changes (each round only drops entries), as the CuTe frontend takes an
  earlier launch's write set from its KIR. A KIR that writes a descriptor (whose base it
  does not name), or a launch without a tensor argument for one of the KIR's outputs, keeps
  its entries. E.g. a launch whose TMA store goes through a descriptor address the kernel
  reads back from the warp-specialize captures, which `translate.writes` cannot bound, no
  longer makes every argument of a later launch stale.

## Recordings

The CPU run skips every launch it records, so a tensor an earlier launch of the host call
writes (counts, prefix sums, offsets the GPU computes) holds stale data in it: a kernel
whose metadata it is, or whose addresses or predicates depend on it, is refused. `rawptx
record` makes those contents known, run once on a machine with the case's GPU (`record.py`):

```
buck2 run fbcode//lean_kernel_verify/frontend/rawptx:rawptx -- record --case CASE.json \
    --out DIR [--src SRC] [--inputs a,b] [--repeats 2] [--max-elements N]
```

1. The CPU dump of the case into `DIR/cpu`, saving each input's entry arguments
   (`DIR/cpu/args/<input>.pt`) and their digests.
2. The plan (`DIR/plan.json`): per input and launch its identity in the CPU run (entry,
   the sha256 of its PTX, grid, block, dynamic shared memory, the bytes of its scalar
   parameters) and the integer tensors and regions it reads stale and does not write (its
   write set), at most N elements each (2^24), each with the parameter or field that points
   into it. A launch whose write set is unknown records nothing: it may write them.
3. `repeats` runs of the real host on the GPU, each in a fresh process (host state, e.g. a
   one-time setup launch, as in the CPU run), with those arguments.
   * `cuModuleGetFunction` and `cuLaunchKernel(Ex)` of `cuda.bindings.driver` and of
     ctypes `libcuda` are hooked and the real functions run after the hook.
   * Each launch must be the CPU run's (in order), and all launches of an input must use
     one stream.
   * Before a launch with reads, the context is synchronized and each tensor's bytes are
     copied from the address its parameter holds.
   * An 8-byte tensor holding an address in torch's CUDA allocator is not recorded:
     device addresses do not replay on the CPU.
4. `DIR/recorded.json` (version 2): per input and launch its identity (as in the plan)
   and the contents every run recorded alike (a difference is reported and that tensor not
   recorded), with the arguments' directory and digests.

A case replays it with `"recorded": "<path>"`:
* Its inputs take the saved arguments, not the case's setup steps: those may draw random
  values, which another process draws otherwise. The arguments' digests must be the
  recording's.
* Each launch must have the recording's identity: entry, PTX (sha256), scalar parameters,
  grid, block and dynamic shared memory. Another kernel's PTX, other scalars or a
  recording that names no PTX (version 1) fail the dump: the recording is not of this run.
* Each recorded tensor's contents replace the snapshot's (`recorded` in the kernel
  dump), and it is no longer stale. Its loads are then metadata loads like any recorded
  tensor's.

The recording is trusted: the host's real run on the case's GPU, whose contents before
each launch, with the device synchronized and one stream, are what that launch reads.
Nondeterministic contents show as runs that differ. A host that sizes its launches from
the device (an SM count other than the case's `num_sms`) fails the launch check.

## Limits

* Occupancy answers are `num_sms * CTAs per SM / cluster size` (no GPC structure), with
  the registers of the binary's ptxas, not the host's pinned one.
* Multi-lane TMA issue is refused unless the case's `ptxas` version is one whose issuing
  LKV measured (`tma.ISSUE_PTXAS`); a driver-JIT module has no version.
* PTX without `.loc` (stripped TLX PTX): one run of barrier slots can serve several roles,
  and P0-2 then reports UNDECIDED where the slots split between roles by design.
* With `.loc`, the slots of one TLX allocation stay one barrier array even where different
  roles use different slots of it: check a P0-2 ledger finding of such an array with the
  TLX frontend.
* Host code that builds a tensormap through cuda-python's own `CUtensorMap` object: its
  address alignment is the binding's and not checked (the ctypes path's is).
* `cuStreamIsCapturing` always answers "not capturing", `cuThreadExchangeStreamCaptureMode`
  keeps one mode for the process.
* `intended_writes` is per kernel name: two PTX modules of one kernel share it.
* Host code a case does not reach is not checked; a Triton integer or pointer-alignment
  specialization of the PTX that the host does not guard is checked only on the case's
  inputs.
* The flags a host passes to ptxas are recorded (`dump.json` `rawptx.ptxas_runs`,
  `modules`); they change the SASS, not the PTX that is analyzed.
