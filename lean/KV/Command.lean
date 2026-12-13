/-
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
-/

/-
One evaluation per input. `#lkv_check kernel input s₁ … sₙ` (frontend/emit_lean.py writes one per
input) evaluates `kernel` on `input` once and decides every spec `sᵢ` from that evaluation:

1. it compiles and runs `checkAllKeep [s₁, …, sₙ] 0 kernel input`: `checkAll`'s report and
   decisions (one `eval`, then the report and the decision `decide (Holds sᵢ kernel input)` of
   every spec from the same run, computing the analyses they share, e.g. the run's barrier
   ledgers, once for all of them: `Shared`, `checkAll_snd`) with that run and its analyses,
   which a dedicated task then lets go of (freeing them took a third of a large check; the
   next check waits for that task before it evaluates, `pendingFree`). It prints the report
   (`Report.render`, as `#eval KV.runCase` prints it);
2. it adds the axiom `(checkAllKeep [s₁, …, sₙ] 0 kernel input).1.2 = [b₁, …, bₙ]` (that is,
   `(checkAll …).2`), the decisions as the compiled evaluator computed them. This is the trust
   of `native_decide`, which in Lean 4.34 evaluates its decision with `evalConst` and adds the
   axiom `e = true` (Lean.Meta.Native): here the evaluated term is a list of decisions instead
   of one;
3. per spec it adds a theorem, `KV.Holds sᵢ kernel input` if `bᵢ`, else
   `¬ KV.Holds sᵢ kernel input`, proved from the axiom by `holds_of_verdicts` /
   `not_holds_of_verdicts` (the kernel checks it; nothing is evaluated again), named as the
   per-spec `native_decide` theorems were (`P0_1_bounds__input0_…`);
4. it prints `THEOREM <input> <label> PASS` (resp. `FAIL`) per spec once its theorem
   (resp. its negation) is in the environment: scripts/lkv.py takes the verdict from these lines
   and requires the report's `VERDICT` lines to agree.

`#lkv_check_p1` is the same with the P1 report (`runP1`), `#lkv_check_nb` with the P0-6 report
(`runNb`). Before, every spec had its own
`native_decide` theorem, each evaluating the kernel again (1 + number of specs evaluations per
input, the report's included); now an input costs one evaluation.
-/
import Lean.Elab.Command
import Lean.Compiler.Options
import KV.Check
import KV.Load
import KV.Tickets
import KV.Cursors

namespace KV

/-- The decisions of the specs `ss` for kernel `k` on input `i`. -/
def verdicts (ss : List SpecId) (k : Kernel) (i : Input) : List Bool :=
  ss.map fun s => decide (Holds s k i)

/-- `checkAll`, with the run and the shared analyses it computed them from (`none` if the
evaluation failed): `#lkv_check` evaluates this and lets go of them in a thread of its own. -/
def checkAllKeep (ss : List SpecId) (kind : Nat) (k : Kernel) (i : Input) :
    (Report × List Bool) × Option (Run × Shared) :=
  match eval k i with
  | .error e => ((report kind ss k i (.error e), ss.map fun _ => false), none)
  | .ok r =>
    let sh := Shared.of r
    match r.handoffError sh.ledgers with
    | some e => ((report.failed ss k i e, ss.map fun _ => false), some (r, sh))
    | none => ((report.reportRun kind ss k i r sh, ss.map (·.holdsWith r sh)), some (r, sh))

/-- One evaluation of `k` on `i`: the report of the specs `ss` (`kind` 0 the P0 report, 1 the P1
report, 2 the P0-6 report) and their decisions, both from the same run and its shared analyses
(`Shared`: barrier ledgers, P1 ledgers, P0-1's, P0-3's and P0-5's decisions, P0-6's and P0-7's
analyses, the P1 pair searches; `checkAllKeep`). -/
def checkAll (ss : List SpecId) (kind : Nat) (k : Kernel) (i : Input) : Report × List Bool :=
  (checkAllKeep ss kind k i).1

theorem decide_runHolds (s : SpecId) (x : Except EvalError Run) :
    decide (RunHolds s x) = (match x with
      | .ok r => r.handoffsShown (Thunk.mk fun _ => r.ledgers) && s.holdsB r
      | .error _ => false) := by
  cases x with
  | error _ => rfl
  | ok r =>
    show decide (r.handoffsShown _ = true ∧ s.Holds r) = (r.handoffsShown _ && s.holdsB r)
    rw [← decide_holds s r]
    cases r.handoffsShown (Thunk.mk fun _ => r.ledgers) <;> simp

/-- The decisions `checkAll` computes from the shared analyses are the specs' decisions
(`holdsWith_of`; the open handoff reads from the same ledgers, `Run.ledgersPar_eq`). -/
theorem checkAll_snd (ss : List SpecId) (kind : Nat) (k : Kernel) (i : Input) :
    (checkAll ss kind k i).2 = verdicts ss k i := by
  have e : verdicts ss k i = ss.map fun s => match eval k i with
      | .ok r => r.handoffsShown (Thunk.mk fun _ => r.ledgers) && s.holdsB r
      | .error _ => false := by
    unfold verdicts; exact List.map_congr_left fun s _ => decide_runHolds s (eval k i)
  rw [e]; unfold checkAll checkAllKeep
  cases eval k i with
  | error _ => rfl
  | ok r =>
    have hl : (Shared.of r).ledgers.get = (Thunk.mk fun _ => r.ledgers : Thunk Ledgers).get :=
      Run.ledgersPar_eq r
    simp only [Run.handoffError_congr r hl]
    cases h : r.handoffError (Thunk.mk fun _ => r.ledgers) with
    | some _ => simp [Run.handoffsShown, h]
    | none =>
      simp only [Run.handoffsShown, h, Option.isNone_none, Bool.true_and]
      exact List.map_congr_left fun s _ => holdsWith_of s r

/-- `checkAll_snd` as the axiom of `#lkv_check` states it (step 2: about the term it evaluated). -/
theorem checkAllKeep_snd (ss : List SpecId) (kind : Nat) (k : Kernel) (i : Input) :
    (checkAllKeep ss kind k i).1.2 = verdicts ss k i :=
  checkAll_snd ss kind k i

theorem holds_of_verdicts {ss : List SpecId} {k : Kernel} {i : Input} {bs : List Bool}
    (h : verdicts ss k i = bs) (j : Nat) (s : SpecId) (hs : ss[j]? = some s)
    (hb : bs[j]? = some true) : Holds s k i := by
  subst h
  rw [verdicts, List.getElem?_map, hs] at hb
  exact of_decide_eq_true (Option.some.inj hb)

theorem not_holds_of_verdicts {ss : List SpecId} {k : Kernel} {i : Input} {bs : List Bool}
    (h : verdicts ss k i = bs) (j : Nat) (s : SpecId) (hs : ss[j]? = some s)
    (hb : bs[j]? = some false) : ¬ Holds s k i := by
  subst h
  rw [verdicts, List.getElem?_map, hs] at hb
  exact of_decide_eq_false (Option.some.inj hb)

def SpecId.ctorName : SpecId → String
  | .bounds => "bounds" | .tripCount => "tripCount" | .coverage => "coverage"
  | .barrier => "barrier" | .maskElision => "maskElision" | .namedBarriers => "namedBarriers"
  | .tmemReuse => "tmemReuse" | .storeReuse => "storeReuse" | .proxyFence => "proxyFence" | .gwait => "gwait"
  | .reduceOrder => "reduceOrder" | .schedInvariant => "schedInvariant" | .nondetStore => "nondetStore"

def SpecId.every : List SpecId :=
  [.bounds, .tripCount, .coverage, .barrier, .maskElision, .namedBarriers, .tmemReuse, .storeReuse,
   .proxyFence, .gwait, .reduceOrder, .schedInvariant, .nondetStore]

open Lean Elab Command Meta

def SpecId.expr (s : SpecId) : Lean.Expr := mkConst (`KV.SpecId ++ Name.mkSimple s.ctorName)

def specListExpr (ss : List SpecId) : Lean.Expr :=
  ss.foldr (fun s acc => mkApp3 (mkConst ``List.cons [Level.zero]) (mkConst ``SpecId) s.expr acc)
    (mkApp (mkConst ``List.nil [Level.zero]) (mkConst ``SpecId))

/-- The task freeing the previous `#lkv_check`'s run and analyses, while it may still run: the
next check waits for it before it evaluates, so that at most one free runs, never beside an
evaluation (`lkvCheck`). -/
initialize pendingFree : IO.Ref (Option (Task (Except IO.Error Unit))) ← IO.mkRef none

unsafe def evalCheckUnsafe (n : Name) : CoreM ((Report × List Bool) × Option (Run × Shared)) :=
  evalConst ((Report × List Bool) × Option (Run × Shared)) n

@[implemented_by evalCheckUnsafe]
opaque evalCheck (n : Name) : CoreM ((Report × List Bool) × Option (Run × Shared))

/-- Steps 1-4 of the module doc. -/
def lkvCheck (kind : Nat) (kId iId : Syntax) (specIds : Array Syntax) : CommandElabM Unit := do
  let ss ← specIds.toList.mapM fun s =>
    match SpecId.every.find? (·.ctorName == s.getId.toString) with
    | some x => pure x
    | none => throwErrorAt s "#lkv_check: unknown spec {s.getId}"
  let lines ← liftTermElabM do
    let kName ← realizeGlobalConstNoOverloadWithInfo kId
    let iName ← realizeGlobalConstNoOverloadWithInfo iId
    let kE := mkConst kName
    let iE := mkConst iName
    let ssE := specListExpr ss
    let p1E := mkNatLit kind
    let reportE := mkConst ``Report
    let boolsE := mkApp (mkConst ``List [Level.zero]) (mkConst ``Bool)
    let pairE := mkApp2 (mkConst ``Prod [Level.zero, Level.zero]) reportE boolsE
    let keptE := mkApp (mkConst ``Option [Level.zero])
      (mkApp2 (mkConst ``Prod [Level.zero, Level.zero]) (mkConst ``Run) (mkConst ``Shared))
    let e := mkApp4 (mkConst ``checkAllKeep) ssE p1E kE iE
    let noAsync (o : Options) : Options := Elab.async.set o false
    -- 1. one evaluation, as `native_decide` runs its decision (Lean.Meta.Native.nativeEqTrue)
    let (rep, bs) ← withoutModifyingEnv do
      let aux ← mkAuxDeclName `_lkv_check
      let decl := Declaration.defnDecl {
        name := aux, levelParams := [], type := mkApp2 (mkConst ``Prod [Level.zero, Level.zero]) pairE keptE,
        value := e, hints := .abbrev, safety := .safe }
      modifyEnv (markMeta · aux)
      withOptions noAsync do
      withOptions (Compiler.compiler.postponeCompile.set · false) do
      withOptions (Compiler.compiler.relaxedMetaCheck.set · true) do
        addAndCompile decl
      -- the previous check's free ends before this evaluation allocates
      if let some t ← pendingFree.get then
        let _ ← IO.wait t
        pendingFree.set none
      let (res, kept) ← evalCheck aux
      -- the run and its analyses are let go of in a thread of their own: on a large kernel,
      -- freeing their objects one by one took a third of the check. The task is kept until the
      -- next check waits for it (the process does not wait for it at its end).
      pendingFree.set (some (← IO.asTask (prio := .dedicated) (Runtime.hold kept)))
      pure res
    logInfo m!"{rep.render}"
    if bs.length != ss.length then
      throwError "#lkv_check: {bs.length} decisions for {ss.length} specs"
    -- 2. the axiom: the decisions the compiled evaluator computed
    let bsE := toExpr bs
    let axName := iName ++ `_lkv_native_ax
    let sndE := mkApp3 (mkConst ``Prod.snd [Level.zero, Level.zero]) reportE boolsE
      (mkApp3 (mkConst ``Prod.fst [Level.zero, Level.zero]) pairE keptE e)
    withOptions noAsync <| addDecl (.axiomDecl {
      name := axName, levelParams := [], isUnsafe := false,
      type := mkApp3 (mkConst ``Eq [Level.one]) boolsE sndE bsE })
    -- 3. the theorems
    let vE := mkApp3 (mkConst ``verdicts) ssE kE iE
    let h0Name := iName ++ `_lkv_verdicts
    let h0 := mkAppN (mkConst ``Eq.trans [Level.one]) #[boolsE, vE, sndE, bsE,
      mkAppN (mkConst ``Eq.symm [Level.one]) #[boolsE, sndE, vE, mkAppN (mkConst ``checkAllKeep_snd) #[ssE, p1E, kE, iE]],
      mkConst axName]
    withOptions noAsync <| addDecl (.thmDecl {
      name := h0Name, levelParams := [], type := mkApp3 (mkConst ``Eq [Level.one]) boolsE vE bsE, value := h0 })
    let ns ← getCurrNamespace
    let optSpec := mkApp (mkConst ``Option [Level.zero]) (mkConst ``SpecId)
    let optBool := mkApp (mkConst ``Option [Level.zero]) (mkConst ``Bool)
    let mut lines := #[]
    for (s, j) in ss.zipIdx do
      let b := bs[j]!
      let label := s.label
      let name := ns ++ Name.mkSimple s!"{label.replace "-" "_"}_{s.ctorName}__{iId.getId.toString}"
      let holds := mkApp3 (mkConst ``Holds) s.expr kE iE
      let someS := mkApp2 (mkConst ``Option.some [Level.zero]) (mkConst ``SpecId) s.expr
      let someB := mkApp2 (mkConst ``Option.some [Level.zero]) (mkConst ``Bool) (toExpr b)
      let lemma := if b then ``holds_of_verdicts else ``not_holds_of_verdicts
      let value := mkAppN (mkConst lemma) #[ssE, kE, iE, bsE, mkConst h0Name, mkNatLit j, s.expr,
        mkApp2 (mkConst ``Eq.refl [Level.one]) optSpec someS, mkApp2 (mkConst ``Eq.refl [Level.one]) optBool someB]
      withOptions noAsync <| addDecl (.thmDecl {
        name, levelParams := [], type := if b then holds else mkNot holds, value })
      -- 4.
      lines := lines.push s!"THEOREM {rep.input.name} {label} {if b then "PASS" else "FAIL"}"
    return lines
  logInfo m!"{"\n".intercalate lines.toList}"

/-- `lkv_kernel% "F"` (`lkv_input% "F"`): the KIR data file `F` (KV/Load.lean; a path relative to
the Lean file's directory, as `include_str`'s) as `KV.Load.kernel "<its text>"`
(`KV.Load.input`), an error if it does not decode. -/
syntax (name := lkvKernelData) "lkv_kernel% " str : term
@[inherit_doc lkvKernelData] syntax (name := lkvInputData) "lkv_input% " str : term

open Lean.Elab.Term in
/-- The data file of `stx` (`lkv_kernel%` / `lkv_input%`), checked by `error` (why it does not
decode, if it does not), as `f "<its text>"`. -/
def elabLkvData (f : Name) (error : String → Option String) (stx : Syntax) : TermElabM Lean.Expr := do
  let some path := stx[1].isStrLit? | throwUnsupportedSyntax
  let dir := ((System.FilePath.mk (← readThe Core.Context).fileName).parent).getD "."
  let text ← IO.FS.readFile (dir / path)
  if let some e := error text then throwError "{path}: {e}"
  return mkApp (mkConst f) (mkStrLit text)

@[term_elab lkvKernelData] def elabLkvKernel : Term.TermElab := fun stx _ =>
  elabLkvData ``Load.kernel (fun s => match Load.kernelE s with | .ok _ => none | .error e => some e) stx

@[term_elab lkvInputData] def elabLkvInput : Term.TermElab := fun stx _ =>
  elabLkvData ``Load.input (fun s => match Load.inputE s with | .ok _ => none | .error e => some e) stx
/-- KIR change 38: the ticket certificate of kernel `k` on input `i` holds (`Tickets.certify`):
every spec of `ss` decided on the representative claim schedule decides the same on every
schedule. -/
def TicketsCertified (ss : List SpecId) (k : Kernel) (i : Input) : Prop := (Tickets.certify ss k i).ok = true

/-- The cursor certificate of kernel `k` on input `i` holds (`Cursors.certify`): every spec of
`ss` that holds on the representative claim schedule holds on every order of the fetch-adds. -/
def CursorsCertified (ss : List SpecId) (k : Kernel) (i : Input) : Prop := (Cursors.certify ss k i).ok = true

unsafe def evalCertUnsafe (n : Name) : CoreM Tickets.Cert :=
  evalConst Tickets.Cert n

@[implemented_by evalCertUnsafe]
opaque evalCert (n : Name) : CoreM Tickets.Cert

/-- A certificate command (`#lkv_schedules`, `#lkv_cursors`) `cmd kernel input s₁ … sₙ`: evaluates
`certify ss kernel input` (a `Tickets.Cert`) as `#lkv_check` evaluates its decisions; when it
certifies, adds the axiom `(certify …).ok = true` and the theorem `prop ss kernel input`, named
`<tag>__<input>`, and prints `<TAG> <input> certified (<runs> runs)` (with `, <why>` before the
parenthesis when a certified `why` is not empty), else `<TAG> <input> not certified: <why>`. -/
def lkvCertificate (cmd tag : String) (certify prop : Name) (kId iId : Syntax) (specIds : Array Syntax) :
    CommandElabM Unit := do
  let ss ← specIds.toList.mapM fun s =>
    match SpecId.every.find? (·.ctorName == s.getId.toString) with
    | some x => pure x
    | none => throwErrorAt s "{cmd}: unknown spec {s.getId}"
  let line ← liftTermElabM do
    let kName ← realizeGlobalConstNoOverloadWithInfo kId
    let iName ← realizeGlobalConstNoOverloadWithInfo iId
    let kE := mkConst kName
    let iE := mkConst iName
    let ssE := specListExpr ss
    let certE := mkConst ``Tickets.Cert
    let e := mkApp3 (mkConst certify) ssE kE iE
    let noAsync (o : Options) : Options := Elab.async.set o false
    let cert ← withoutModifyingEnv do
      let aux ← mkAuxDeclName (Name.mkSimple s!"_lkv_{tag}")
      let decl := Declaration.defnDecl {
        name := aux, levelParams := [], type := certE, value := e, hints := .abbrev, safety := .safe }
      modifyEnv (markMeta · aux)
      withOptions noAsync do
      withOptions (Compiler.compiler.postponeCompile.set · false) do
      withOptions (Compiler.compiler.relaxedMetaCheck.set · true) do
        addAndCompile decl
      evalCert aux
    let up := tag.toUpper
    if !cert.ok then
      return s!"{up} {cert.input} not certified: {cert.why}"
    let boolE := mkConst ``Bool
    let okE := mkApp (mkConst ``Tickets.Cert.ok) e
    let axName := iName ++ Name.mkSimple s!"_lkv_{tag}_ax"
    withOptions noAsync <| addDecl (.axiomDecl {
      name := axName, levelParams := [], isUnsafe := false,
      type := mkApp3 (mkConst ``Eq [Level.one]) boolE okE (mkConst ``Bool.true) })
    let ns ← getCurrNamespace
    withOptions noAsync <| addDecl (.thmDecl {
      name := ns ++ Name.mkSimple s!"{tag}__{iId.getId.toString}", levelParams := [],
      type := mkApp3 (mkConst prop) ssE kE iE, value := mkConst axName })
    let more := if cert.why.isEmpty then "" else s!", {cert.why}"
    return s!"{up} {cert.input} certified ({cert.runs} runs{more})"
  logInfo m!"{line}"

/-- `#lkv_schedules kernel input s₁ … sₙ` (KIR change 38): the ticket certificate
(`Tickets.certify`, `TicketsCertified`; `lkvCertificate`): `SCHEDULES <input> certified (<runs>
runs)`, else `SCHEDULES <input> not certified: <why>`. -/
def lkvSchedules (kId iId : Syntax) (specIds : Array Syntax) : CommandElabM Unit :=
  lkvCertificate "#lkv_schedules" "schedules" ``Tickets.certify ``TicketsCertified kId iId specIds

/-- `#lkv_cursors kernel input s₁ … sₙ`: the cursor certificate (`Cursors.certify`,
`CursorsCertified`; `lkvCertificate`): `CURSORS <input> certified (<runs> runs, <n> node
evaluations)`, else `CURSORS <input> not certified: <why>`. -/
def lkvCursors (kId iId : Syntax) (specIds : Array Syntax) : CommandElabM Unit :=
  lkvCertificate "#lkv_cursors" "cursors" ``Cursors.certify ``CursorsCertified kId iId specIds

syntax (name := lkvCheckCmd) "#lkv_check " ident ident ident* : command
syntax (name := lkvCheckP1Cmd) "#lkv_check_p1 " ident ident ident* : command
syntax (name := lkvCheckNbCmd) "#lkv_check_nb " ident ident ident* : command

@[command_elab lkvCheckCmd] def elabLkvCheck : CommandElab := fun stx =>
  lkvCheck 0 stx[1] stx[2] stx[3].getArgs

@[command_elab lkvCheckP1Cmd] def elabLkvCheckP1 : CommandElab := fun stx =>
  lkvCheck 1 stx[1] stx[2] stx[3].getArgs

@[command_elab lkvCheckNbCmd] def elabLkvCheckNb : CommandElab := fun stx =>
  lkvCheck 2 stx[1] stx[2] stx[3].getArgs

syntax (name := lkvSchedulesCmd) "#lkv_schedules " ident ident ident* : command

@[command_elab lkvSchedulesCmd] def elabLkvSchedules : CommandElab := fun stx =>
  lkvSchedules stx[1] stx[2] stx[3].getArgs

syntax (name := lkvCursorsCmd) "#lkv_cursors " ident ident ident* : command

@[command_elab lkvCursorsCmd] def elabLkvCursors : CommandElab := fun stx =>
  lkvCursors stx[1] stx[2] stx[3].getArgs

end KV
