/-
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
-/

/-
New copies of a kernel's objects (`Copy.kernel`), equal to the originals (`Copy.kernel_eq`), and
of the integer arrays of a host's tables (`Copy.ints`). The evaluator gives each thread that
evaluates CTAs its own copy (Eval.lean `Host.copy`, `evalAll`): threads that read the same
objects update their reference counts at once, which the runtime does atomically on an object
shared between threads, and those updates of the same few cache lines from many cores cost more
than the evaluation they serve. Every constructor is rebuilt with copies of its fields (a shared
object is never reused in place), strings through their characters, big integers by arithmetic,
arrays by `Array.map` (which writes a new array when its argument is shared).
-/
import KV.IR

namespace KV.Copy

/-- A new string equal to `s`. -/
def str (s : String) : String := String.ofList s.toList

theorem str_eq (s : String) : str s = s := String.ofList_toList

def nats (l : List Nat) : List Nat := l.map id

theorem nats_eq (l : List Nat) : nats l = l := List.map_id l

/-- `n`, through a call the compiler does not see into: it compiles a constructor rebuilt from
the matched object's own fields to that object, and one rebuilt with `nat w` to a new one. -/
@[noinline] def nat (n : Nat) : Nat := n

/-- `x` as a new object if it is a big integer (one past the runtime's small integers, which are
not objects). -/
def int (x : Int) : Int := x + 1 - 1

theorem int_eq (x : Int) : int x = x := by simp [int]

theorem int_id : int = id := funext int_eq

def ints (a : Array Int) : Array Int := a.map int

theorem ints_eq (a : Array Int) : ints a = a := by simp [ints, int_id]

mutual
def expr : Expr → Expr
  | .const v w => .const (int v) w
  | .var x w => .var (str x) w
  | .pid a w => .pid a (nat w)
  | .nprog a w => .nprog a (nat w)
  | .bin o a b w addr => .bin o (expr a) (expr b) w addr
  | .cmp o a b w => .cmp o (expr a) (expr b) w
  | .select c a b w => .select (expr c) (expr a) (expr b) w
  | .ext s a w => .ext s (expr a) w
  | .trunc a w addr => .trunc (expr a) w addr
  | .load t index w => .load (str t) (exprs index) w

def exprs : List Expr → List Expr
  | [] => []
  | e :: es => expr e :: exprs es
end

mutual
theorem expr_eq : (e : Expr) → expr e = e
  | .const v w => by simp [expr, int_eq]
  | .pid .. | .nprog .. => rfl
  | .var x w => by simp [expr, str_eq]
  | .bin o a b w addr => by simp [expr, expr_eq a, expr_eq b]
  | .cmp o a b w => by simp [expr, expr_eq a, expr_eq b]
  | .select c a b w => by simp [expr, expr_eq c, expr_eq a, expr_eq b]
  | .ext s a w => by simp [expr, expr_eq a]
  | .trunc a w addr => by simp [expr, expr_eq a]
  | .load t index w => by simp [expr, str_eq, exprs_eq index]

theorem exprs_eq : (es : List Expr) → exprs es = es
  | [] => rfl
  | e :: es => by simp [exprs, expr_eq e, exprs_eq es]
end

def optExpr : Option Expr → Option Expr
  | some e => some (expr e)
  | none => none

theorem optExpr_eq (o : Option Expr) : optExpr o = o := by cases o <;> simp [optExpr, expr_eq]

def texpr : TExpr → TExpr
  | .range s e shape w => .range (int s) (int e) (nats shape) w
  | .splat a shape w => .splat (expr a) (nats shape) w
  | .bcast a axis shape w => .bcast (texpr a) axis (nats shape) w
  | .expand a axis shape w => .expand (texpr a) axis (nats shape) w
  | .bin o a b shape w addr => .bin o (texpr a) (texpr b) (nats shape) w addr
  | .cmp o a b shape w => .cmp o (texpr a) (texpr b) (nats shape) w
  | .select c a b shape w => .select (texpr c) (texpr a) (texpr b) (nats shape) w
  | .full v shape w => .full (int v) (nats shape) w
  | .ext s a shape w => .ext s (texpr a) (nats shape) w
  | .trunc a shape w addr => .trunc (texpr a) (nats shape) w addr

theorem texpr_eq : (t : TExpr) → texpr t = t
  | .range .. => by simp [texpr, int_eq, nats_eq]
  | .splat a .. => by simp [texpr, expr_eq, nats_eq]
  | .bcast a .. => by simp [texpr, texpr_eq a, nats_eq]
  | .expand a .. => by simp [texpr, texpr_eq a, nats_eq]
  | .bin _ a b .. => by simp [texpr, texpr_eq a, texpr_eq b, nats_eq]
  | .cmp _ a b .. => by simp [texpr, texpr_eq a, texpr_eq b, nats_eq]
  | .select c a b .. => by simp [texpr, texpr_eq c, texpr_eq a, texpr_eq b, nats_eq]
  | .full .. => by simp [texpr, int_eq, nats_eq]
  | .ext _ a .. => by simp [texpr, texpr_eq a, nats_eq]
  | .trunc a .. => by simp [texpr, texpr_eq a, nats_eq]

def optTExpr : Option TExpr → Option TExpr
  | some t => some (texpr t)
  | none => none

theorem optTExpr_eq (o : Option TExpr) : optTExpr o = o := by cases o <;> simp [optTExpr, texpr_eq]

def rect (r : TmemRect) : TmemRect := { r with lane := expr r.lane, col := expr r.col }

theorem rect_eq (r : TmemRect) : rect r = r := by simp [rect, expr_eq]

theorem rect_id : rect = id := funext rect_eq

def byteRun (b : ByteRun) : ByteRun := { b with what := str b.what }

theorem byteRun_eq (b : ByteRun) : byteRun b = b := by simp [byteRun, str_eq]

theorem byteRun_id : byteRun = id := funext byteRun_eq

def event : Event → Event
  | .bar_init bar idx count loc => .bar_init (str bar) (expr idx) (expr count) (str loc)
  | .inval bar idx joined loc => .inval (str bar) (expr idx) joined (str loc)
  | .arrive bar idx n perWarp cta every who loc =>
    .arrive (str bar) (expr idx) n perWarp (optExpr cta) every (who.map fun (a, b) => (expr a, expr b)) (str loc)
  | .commit_arrive bar idx mask loc => .commit_arrive (str bar) (expr idx) (optExpr mask) (str loc)
  | .expect_tx bar idx bytes cta loc => .expect_tx (str bar) (expr idx) (expr bytes) (optExpr cta) (str loc)
  | .wait bar idx parity cta loc => .wait (str bar) (expr idx) (expr parity) (optExpr cta) (str loc)
  | .wait_reach bar lo hi loc => .wait_reach (str bar) (expr lo) (expr hi) (str loc)
  | .tma_load desc coords bar idx mask leader loc =>
    .tma_load (str desc) (exprs coords) (str bar) (expr idx) (optExpr mask) leader (str loc)
  | .tma_gather4 desc coords bar idx loc => .tma_gather4 (str desc) (exprs coords) (str bar) (expr idx) (str loc)
  | .complete_tx bar idx bytes cta loc => .complete_tx (str bar) (expr idx) (expr bytes) (optExpr cta) (str loc)
  | .tma_store desc coords issuer loc => .tma_store (str desc) (exprs coords) issuer (str loc)
  | .tma_reduce desc coords red issuer loc => .tma_reduce (str desc) (exprs coords) red issuer (str loc)
  | .gload t offs mask loc => .gload (str t) (texpr offs) (optTExpr mask) (str loc)
  | .gstore t offs mask nondet issuer loc => .gstore (str t) (texpr offs) (optTExpr mask) nondet issuer (str loc)
  | .gatomic t offs mask red nondet issuer loc =>
    .gatomic (str t) (texpr offs) (optTExpr mask) red nondet issuer (str loc)
  | .work fields loc => .work (fields.map fun (n, e) => (str n, expr e)) (str loc)
  | .tmem inst warp rects mask site maybe loc =>
    .tmem inst (expr warp) (rects.map rect) (optExpr mask) (str site) maybe (str loc)
  | .tmem_wait ld maybe loc => .tmem_wait ld maybe (str loc)
  | .named_bar id count sync all loc => .named_bar (expr id) (expr count) sync all (str loc)
  | .nb_open certain why loc => .nb_open certain (str why) (str loc)
  | .nb_rep isBegin key loc => .nb_rep isBegin (str key) (str loc)
  | .bulk_store kind warp lane sym src bytes tmap misses loc =>
    .bulk_store kind (expr warp) (optExpr lane) (str sym) (expr src) bytes
      (tmap.map fun (b, a) => (str b, expr a)) (misses.map byteRun) (str loc)
  | .bulk_commit loc => .bulk_commit (str loc)
  | .bulk_wait n read loc => .bulk_wait n read (str loc)
  | .smem_write sym offs bytes warp lane sync async cta slot aproxy misses loc =>
    .smem_write (str sym) (texpr offs) bytes (expr warp) (optExpr lane) sync async (optExpr cta)
      (slot.map fun (b, i, d) => (str b, expr i, d)) aproxy (misses.map byteRun) (str loc)
  | .smem_read sym offs bytes mask warp lane cta loc =>
    .smem_read (str sym) (texpr offs) bytes (optTExpr mask) (optExpr warp) (optExpr lane) (optExpr cta) (str loc)
  | .proxy_fence warp lane cluster loc => .proxy_fence (optExpr warp) (optExpr lane) cluster (str loc)
  | .tmap_write base addr warp loc => .tmap_write (str base) (expr addr) (expr warp) (str loc)
  | .warp_sync loc => .warp_sync (str loc)
  | .handoff_put chan value index async loc =>
    .handoff_put (str chan) (expr value) (optExpr index) (async.map fun (a, s, b) => (expr a, str s, expr b)) (str loc)
  | .handoff_get chan var index loc => .handoff_get (str chan) (str var) (optExpr index) (str loc)
  | .gsig t index value data loc => .gsig (str t) (expr index) (expr value) data (str loc)
  | .gwait t index tag var loc => .gwait (str t) (expr index) (expr tag) (var.map fun (v, w) => (str v, w)) (str loc)
  | .gclaim t index value var w loc => .gclaim (str t) (expr index) (expr value) (str var) w (str loc)
  | .rput chan ord field value loc => .rput (str chan) (expr ord) field (expr value) (str loc)
  | .rget chan ord field var w loc => .rget (str chan) (expr ord) field (str var) w (str loc)
  | .gtake t index accept var w loc => .gtake (str t) (expr index) (expr accept) (str var) w (str loc)
  | .gdirty t index loc => .gdirty (str t) (expr index) (str loc)
  | .unknown var w why loc => .unknown (str var) w (str why) (str loc)
  | .ctr_init ctr loc => .ctr_init (str ctr) (str loc)
  | .ctr_add ctr n cta loc => .ctr_add (str ctr) (expr n) (optExpr cta) (str loc)
  | .ctr_wait ctr cmp bound loc => .ctr_wait (str ctr) cmp (expr bound) (str loc)
  | .gstore_part t offs mask part nondet loc =>
    .gstore_part (str t) (texpr offs) (optTExpr mask) part nondet (str loc)

theorem event_eq (e : Event) : event e = e := by
  cases e <;> simp [event, str_eq, expr_eq, exprs_eq, optExpr_eq, texpr_eq, optTExpr_eq, rect_id, byteRun_id]

mutual
def stmt : Stmt → Stmt
  | .«let» x e lazy loc => .«let» (str x) (expr e) lazy (str loc)
  | .«for» x lb ub step body loc => .«for» (str x) (expr lb) (expr ub) (expr step) (stmts body) (str loc)
  | .«while» c body maxIters loc => .«while» (expr c) (stmts body) maxIters (str loc)
  | .«if» c t e loc => .«if» (expr c) (stmts t) (stmts e) (str loc)
  | .event ev => .event (event ev)
  | .assert c msg loc => .assert (expr c) (str msg) (str loc)
  | .assume c msg loc => .assume (expr c) (str msg) (str loc)
  | .val i loc => .val i (str loc)

def stmts : List Stmt → List Stmt
  | [] => []
  | s :: ss => stmt s :: stmts ss
end

mutual
theorem stmt_eq : (s : Stmt) → stmt s = s
  | .«let» .. => by simp [stmt, str_eq, expr_eq]
  | .«for» _ _ _ _ body _ => by simp [stmt, str_eq, expr_eq, stmts_eq body]
  | .«while» _ body _ _ => by simp [stmt, str_eq, expr_eq, stmts_eq body]
  | .«if» _ t e _ => by simp [stmt, str_eq, expr_eq, stmts_eq t, stmts_eq e]
  | .event ev => by simp [stmt, event_eq]
  | .assert .. => by simp [stmt, str_eq, expr_eq]
  | .assume .. => by simp [stmt, str_eq, expr_eq]
  | .val .. => by simp [stmt, str_eq]

theorem stmts_eq : (ss : List Stmt) → stmts ss = ss
  | [] => rfl
  | s :: ss => by simp [stmts, stmt_eq s, stmts_eq ss]
end

def role (r : Role) : Role := { r with name := str r.name, body := stmts r.body, group := str r.group }

theorem role_eq (r : Role) : role r = r := by simp [role, str_eq, stmts_eq]

theorem role_id : role = id := funext role_eq

def tensor (t : Tensor) : Tensor :=
  { t with name := str t.name, shape := exprs t.shape, strides := exprs t.strides,
           segments := t.segments.map fun s => { s with offsets := str s.offsets, per := str s.per },
           box := nats t.box, alloc := t.alloc.map fun (a, b) => (expr a, expr b) }

theorem tensor_eq (t : Tensor) : tensor t = t := by
  rcases t with ⟨_, _, _, _, _, seg, _, _, _, _, _, alloc⟩
  cases seg <;> cases alloc <;> simp [tensor, str_eq, exprs_eq, nats_eq, expr_eq]

theorem tensor_id : tensor = id := funext tensor_eq

def barrier (b : Barrier) : Barrier :=
  { b with name := str b.name, count := expr b.count, num := expr b.num, place := b.place.map fun (s, o) => (str s, o) }

theorem barrier_eq (b : Barrier) : barrier b = b := by
  rcases b with ⟨_, _, _, place⟩
  cases place <;> simp [barrier, str_eq, expr_eq]

theorem barrier_id : barrier = id := funext barrier_eq

/-- A kernel equal to `k` (`kernel_eq`) whose roles, tensors, barriers and parameters are new
objects (`Copy`'s module doc). -/
def kernel (k : Kernel) : Kernel :=
  { k with grid := exprs k.grid, params := k.params.map fun p => { p with name := str p.name },
           tensors := k.tensors.map tensor, barriers := k.barriers.map barrier, roles := k.roles.map role,
           cluster := nats k.cluster }

theorem kernel_eq (k : Kernel) : kernel k = k := by
  simp [kernel, exprs_eq, tensor_id, barrier_id, role_id, nats_eq, str_eq]

end KV.Copy
