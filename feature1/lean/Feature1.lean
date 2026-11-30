/-
Feature 1 paper (shape vector W(x*) for GPS-denied UAV localization):
machine-checked verdicts on its mathematical claims.

Checked with Lean 4.35.0 + Mathlib (project "mathlib-stable" on live.lean-lang.org), 2026-11-17;
re-checked unchanged with Lean 4.36.0 + Mathlib v4.36.0 (commit fc4f59e5), 2026-11-18.

PROVED here (statement of the paper, or its analytic core, is a Lean theorem):
  Prop 3.3   lower semicontinuity (Fatou)            prop_3_3, prop_3_3_real
  Remark 3.4 counterexample values                   remark_3_4
  Prop 3.5   continuity (even for merely continuous f) prop_3_5
  Prop 3.7   Lipschitz estimate, per component       prop_3_7_core
  Remark 3.8 sqrt is not Lipschitz at 0              remark_3_8
  Prop 3.9(i) Hoelder bound                          prop_3_9_i
  Lemma 4.1  algebraic core (cross product constant) lemma_4_1_cross_const, lemma_4_1_turning
  Prop 4.3   from Lemma 4.2(a)                       prop_4_3_of_lemma_4_2a
  Prop 4.4   elementary estimate + constant C1       unit_vector_estimate, chord_angle, prop_4_4_constant
  Lemma 4.5  area bound (already in Mathlib)         lemma_4_5
  Cor 4.7    from Prop 4.4 and Lemma 4.6             inter_symmDiff_subset, cor_4_7
  Example 4.1 all numbers                            example_4_1_*
  Cor 5.5    eventual discrimination                 cor_5_5

DISPROVED here (the literal claim is false; a corrected version is proved next to it):
  "V(x*) is a subset of Omega minus {x*}"            V_not_subset_punctured
  Example 4.1 "O_1, O_2 are subsets of U_17"         example_4_1_obstacle_not_in_U
  Example 4.2 "diam(U_i) <= min dist  ==>  U_i(x*) meets only P"
                                                     example_4_2_diam_claim_false (fix: example_4_2_correct)
  Example 4.3 "O disjoint from the buildings ==> V(x*) cap U_i(x*) = P cap U_i(x*)"
                                                     example_4_3_forces_empty, example_4_3_counterexample
                                                     (fix: example_4_3_correct)
  Figure 4 caption vs N_theta = n * 2^k              fig4_Ntheta_inconsistent
  Table 1, row 2 (1 match listed, 3 candidates)      table1_row2_inconsistent

NOT formalized (checked by hand only, no Lean proof in this file):
  Lemma 4.2 (visibility flips only through a vertex), the wedge-area step of Prop 4.4,
  Lemma 4.6 (translation estimate for finite-perimeter cells), Lemma 5.3 and Theorem 5.4
  for general p (Cor 5.5 is proved directly, without them), the polar change of variables
  behind (4.1), and every experimental claim (Tables 1-2 are only checked for internal
  consistency).
-/
import Mathlib

open MeasureTheory Set Filter Topology
open scoped ENNReal

set_option linter.unusedSectionVars false

noncomputable section

namespace Feature1

/-! ## Section 3: the visible set -/

section Visibility
variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- Points of Ω whose open segment to xs misses O. -/
def visSet (Ω O : Set E) (xs : E) : Set E :=
  {x | x ∈ Ω ∧ ∀ l : ℝ, 0 < l → l < 1 → l • xs + (1 - l) • x ∉ O}

/-- V(x*) of the paper: the interior of the set above. -/
def V (Ω O : Set E) (xs : E) : Set E := interior (visSet Ω O xs)

theorem V_subset (Ω O : Set E) (xs : E) : V Ω O xs ⊆ Ω :=
  fun _ hx => (interior_subset hx).1

/-- If x* is interior to Ω minus O then x* is in V(x*). -/
theorem xs_mem_V {Ω O : Set E} {xs : E} (h : xs ∈ interior (Ω \ O)) : xs ∈ V Ω O xs := by
  obtain ⟨r, hr, hball⟩ := Metric.mem_nhds_iff.mp (mem_interior_iff_mem_nhds.mp h)
  refine mem_interior_iff_mem_nhds.mpr (Filter.mem_of_superset (Metric.ball_mem_nhds xs hr) ?_)
  intro x hx
  refine ⟨(hball hx).1, fun l hl0 hl1 hmem => ?_⟩
  have hseg : l • xs + (1 - l) • x ∈ Metric.ball xs r :=
    (convex_ball xs r) (Metric.mem_ball_self hr) hx hl0.le (by linarith) (by ring)
  exact (hball hseg).2 hmem

/-- DISPROOF. The paper writes V(x*) ⊂ Ω minus {x*}. That fails whenever x* is interior. -/
theorem V_not_subset_punctured {Ω O : Set E} {xs : E} (h : xs ∈ interior (Ω \ O)) :
    ¬ V Ω O xs ⊆ Ω \ {xs} :=
  fun hsub => (hsub (xs_mem_V h)).2 rfl

/-- The setting of the paper's own Remark 3.4: Ω = (0,1), no obstacle, x* = 1/2. -/
example : ¬ V (Ioo (0:ℝ) 1) ∅ (1/2) ⊆ Ioo (0:ℝ) 1 \ {1/2} :=
  V_not_subset_punctured (by rw [sdiff_empty, isOpen_Ioo.interior_eq]; norm_num)

end Visibility

/-! ## Section 3: properties of W -/

section Section3
variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [MeasurableSpace E] [BorelSpace E]

/-- The translated cell c + U. -/
def cell (U : Set E) (c : E) : Set E := {y | y - c ∈ U}

theorem measurableSet_cell {U : Set E} (hU : MeasurableSet U) (c : E) :
    MeasurableSet (cell U c) :=
  (by fun_prop : Continuous fun y : E => y - c).measurable hU

theorem eventually_mem_cell_iff {U : Set E} {x : ℕ → E} {xs y : E}
    (hx : Tendsto x atTop (𝓝 xs)) (hy : y - xs ∉ frontier U) :
    ∀ᶠ n in atTop, (y ∈ cell U (x n) ↔ y ∈ cell U xs) := by
  have ht : Tendsto (fun n => y - x n) atTop (𝓝 (y - xs)) := tendsto_const_nhds.sub hx
  by_cases h : y - xs ∈ interior U
  · filter_upwards [ht.eventually_mem (isOpen_interior.mem_nhds h)] with n hn
    have h1 : y - xs ∈ U := interior_subset h
    have h2 : y - x n ∈ U := interior_subset hn
    exact ⟨fun _ => h1, fun _ => h2⟩
  · have hc : y - xs ∉ closure U := fun hcl => hy ⟨hcl, h⟩
    filter_upwards [ht.eventually_mem (isClosed_closure.isOpen_compl.mem_nhds hc)] with n hn
    have h1 : y - xs ∉ U := fun hU => hc (subset_closure hU)
    have h2 : y - x n ∉ U := fun hU => hn (subset_closure hU)
    exact ⟨fun h3 => absurd h3 h2, fun h3 => absurd h3 h1⟩

theorem ae_notMem_frontier_cell (μ : Measure E) [μ.IsAddRightInvariant] {U : Set E}
    (hU0 : μ (frontier U) = 0) (c : E) : ∀ᵐ y ∂μ, y - c ∉ frontier U := by
  have e : {y : E | ¬ (y - c ∉ frontier U)} = (fun y => y + -c) ⁻¹' frontier U := by
    ext y; simp [sub_eq_add_neg]
  rw [ae_iff, e, measure_preimage_add_right]
  exact hU0

/-- The paper's remark "m(∂U_i) = 0 gives a.e. convergence of the translated cells",
combined with continuous observability (hobs). -/
theorem ae_eventually_mem_iff (μ : Measure E) [μ.IsAddRightInvariant] {U : Set E}
    (hU0 : μ (frontier U) = 0) {Vn : ℕ → Set E} {V0 : Set E} {x : ℕ → E} {xs : E}
    (hx : Tendsto x atTop (𝓝 xs))
    (hobs : ∀ᵐ y ∂μ, ∀ᶠ n in atTop, (y ∈ Vn n ↔ y ∈ V0)) :
    ∀ᵐ y ∂μ, ∀ᶠ n in atTop, (y ∈ Vn n ∩ cell U (x n) ↔ y ∈ V0 ∩ cell U xs) := by
  filter_upwards [hobs, ae_notMem_frontier_cell μ hU0 xs] with y h1 h2
  filter_upwards [h1, eventually_mem_cell_iff hx h2] with n a b
  exact and_congr a b

theorem tendsto_indicator_shift {f : E → ℝ} (hf : Continuous f) {A : ℕ → Set E} {A0 : Set E}
    {x : ℕ → E} {xs y : E} (hx : Tendsto x atTop (𝓝 xs))
    (hy : ∀ᶠ n in atTop, (y ∈ A n ↔ y ∈ A0)) :
    Tendsto (fun n => (A n).indicator (fun y => f (y - x n)) y) atTop
      (𝓝 (A0.indicator (fun y => f (y - xs)) y)) := by
  have hcont : Tendsto (fun n => f (y - x n)) atTop (𝓝 (f (y - xs))) :=
    (hf.tendsto _).comp (tendsto_const_nhds.sub hx)
  by_cases hyA : y ∈ A0
  · rw [Set.indicator_of_mem hyA]
    refine hcont.congr' ?_
    filter_upwards [hy] with n hn
    rw [Set.indicator_of_mem (hn.mpr hyA)]
  · rw [Set.indicator_of_notMem hyA]
    refine tendsto_const_nhds.congr' ?_
    filter_upwards [hy] with n hn
    rw [Set.indicator_of_notMem (fun h => hyA (hn.mp h))]

/-- PROVED: Proposition 3.3 (Fatou), in extended non-negative form.
Vn n plays V(x_n), V0 plays V(x*); hobs is Definition 3.2 for {0,1}-valued indicators. -/
theorem prop_3_3 (μ : Measure E) [μ.IsAddRightInvariant]
    {f : E → ℝ} (hf : Continuous f) {U : Set E} (hU : MeasurableSet U)
    (hU0 : μ (frontier U) = 0)
    {Vn : ℕ → Set E} {V0 : Set E} (hVn : ∀ n, MeasurableSet (Vn n)) (hV0 : MeasurableSet V0)
    {x : ℕ → E} {xs : E} (hx : Tendsto x atTop (𝓝 xs))
    (hobs : ∀ᵐ y ∂μ, ∀ᶠ n in atTop, (y ∈ Vn n ↔ y ∈ V0)) :
    ∫⁻ y in V0 ∩ cell U xs, ENNReal.ofReal (f (y - xs)) ∂μ ≤
      liminf (fun n => ∫⁻ y in Vn n ∩ cell U (x n), ENNReal.ofReal (f (y - x n)) ∂μ) atTop := by
  have hA0 : MeasurableSet (V0 ∩ cell U xs) := hV0.inter (measurableSet_cell hU xs)
  have hAn : ∀ n, MeasurableSet (Vn n ∩ cell U (x n)) :=
    fun n => (hVn n).inter (measurableSet_cell hU (x n))
  have key : ∀ (A : Set E) (c : E), MeasurableSet A →
      ∫⁻ y in A, ENNReal.ofReal (f (y - c)) ∂μ
        = ∫⁻ y, ENNReal.ofReal (A.indicator (fun y => f (y - c)) y) ∂μ := by
    intro A c hA
    rw [← lintegral_indicator hA]
    refine lintegral_congr fun y => ?_
    by_cases hy : y ∈ A <;> simp [hy]
  have key2 : (fun n => ∫⁻ y in Vn n ∩ cell U (x n), ENNReal.ofReal (f (y - x n)) ∂μ)
      = fun n => ∫⁻ y, ENNReal.ofReal
          ((Vn n ∩ cell U (x n)).indicator (fun y => f (y - x n)) y) ∂μ :=
    funext fun n => key _ _ (hAn n)
  rw [key _ _ hA0, key2]
  refine le_trans ?_ (lintegral_liminf_le fun n => ?_)
  · refine lintegral_mono_ae ?_
    filter_upwards [ae_eventually_mem_iff μ hU0 hx hobs] with y hy
    have ht := (ENNReal.continuous_ofReal.tendsto _).comp (tendsto_indicator_shift hf hx hy)
    exact (ht.liminf_eq).ge
  · exact ENNReal.measurable_ofReal.comp
      ((hf.comp (by fun_prop : Continuous fun y : E => y - x n)).measurable.indicator (hAn n))

/-- PROVED: Proposition 3.3 as stated, for real integrals:
0 ≤ w(x*) and w(x*) ≤ liminf w(x_n) (written as: every c < w(x*) is eventually < w(x_n)). -/
theorem prop_3_3_real (μ : Measure E) [μ.IsAddRightInvariant]
    {f : E → ℝ} (hf : Continuous f) {U : Set E} (hf0 : ∀ u ∈ U, 0 ≤ f u)
    (hU : MeasurableSet U) (hU0 : μ (frontier U) = 0)
    {Vn : ℕ → Set E} {V0 : Set E} (hVn : ∀ n, MeasurableSet (Vn n)) (hV0 : MeasurableSet V0)
    {x : ℕ → E} {xs : E} (hx : Tendsto x atTop (𝓝 xs))
    (hobs : ∀ᵐ y ∂μ, ∀ᶠ n in atTop, (y ∈ Vn n ↔ y ∈ V0))
    (hint0 : IntegrableOn (fun y => f (y - xs)) (V0 ∩ cell U xs) μ)
    (hintn : ∀ n, IntegrableOn (fun y => f (y - x n)) (Vn n ∩ cell U (x n)) μ) :
    0 ≤ ∫ y in V0 ∩ cell U xs, f (y - xs) ∂μ ∧
      ∀ c < ∫ y in V0 ∩ cell U xs, f (y - xs) ∂μ,
        ∀ᶠ n in atTop, c < ∫ y in Vn n ∩ cell U (x n), f (y - x n) ∂μ := by
  have hA0 : MeasurableSet (V0 ∩ cell U xs) := hV0.inter (measurableSet_cell hU xs)
  have hAn : ∀ n, MeasurableSet (Vn n ∩ cell U (x n)) :=
    fun n => (hVn n).inter (measurableSet_cell hU (x n))
  have conv : ∀ (A : Set E) (c : E), MeasurableSet A → A ⊆ cell U c →
      IntegrableOn (fun y => f (y - c)) A μ →
      ENNReal.ofReal (∫ y in A, f (y - c) ∂μ) = ∫⁻ y in A, ENNReal.ofReal (f (y - c)) ∂μ := by
    intro A c hA hsub hint
    exact ofReal_integral_eq_lintegral_ofReal hint
      ((ae_restrict_iff' hA).mpr (Filter.Eventually.of_forall fun y hy => hf0 _ (hsub hy)))
  have h33 := prop_3_3 μ hf hU hU0 hVn hV0 hx hobs
  have e2 : (fun n => ∫⁻ y in Vn n ∩ cell U (x n), ENNReal.ofReal (f (y - x n)) ∂μ)
      = fun n => ENNReal.ofReal (∫ y in Vn n ∩ cell U (x n), f (y - x n) ∂μ) :=
    funext fun n => (conv _ _ (hAn n) inter_subset_right (hintn n)).symm
  rw [← conv _ _ hA0 inter_subset_right hint0, e2] at h33
  refine ⟨setIntegral_nonneg hA0 fun y hy => hf0 _ hy.2, fun c hc => ?_⟩
  by_cases hc0 : c < 0
  · exact Filter.Eventually.of_forall fun n =>
      hc0.trans_le (setIntegral_nonneg (hAn n) fun y hy => hf0 _ hy.2)
  · have hc0' : 0 ≤ c := not_lt.mp hc0
    have hlt := lt_of_lt_of_le ((ENNReal.ofReal_lt_ofReal_iff_of_nonneg hc0').mpr hc) h33
    filter_upwards [Filter.eventually_lt_of_lt_liminf hlt] with n hn
    exact (ENNReal.ofReal_lt_ofReal_iff_of_nonneg hc0').mp hn

/-- PROVED: Proposition 3.5 (continuity of each component, hence of W).
Only continuity and boundedness of f are used; the Lipschitz hypothesis is not needed. -/
theorem prop_3_5 (μ : Measure E) [μ.IsAddRightInvariant]
    {f : E → ℝ} (hf : Continuous f) {C : ℝ} (hC0 : 0 ≤ C)
    {Ω U : Set E} (hΩ : MeasurableSet Ω) (hμΩ : μ Ω ≠ ∞)
    (hU : MeasurableSet U) (hU0 : μ (frontier U) = 0)
    {Vn : ℕ → Set E} {V0 : Set E} (hVn : ∀ n, MeasurableSet (Vn n)) (hV0 : MeasurableSet V0)
    (hsub : ∀ n, Vn n ⊆ Ω)
    {x : ℕ → E} {xs : E} (hx : Tendsto x atTop (𝓝 xs))
    (hC : ∀ n, ∀ y ∈ Ω, |f (y - x n)| ≤ C)
    (hobs : ∀ᵐ y ∂μ, ∀ᶠ n in atTop, (y ∈ Vn n ↔ y ∈ V0)) :
    Tendsto (fun n => ∫ y in Vn n ∩ cell U (x n), f (y - x n) ∂μ) atTop
      (𝓝 (∫ y in V0 ∩ cell U xs, f (y - xs) ∂μ)) := by
  have hA0 : MeasurableSet (V0 ∩ cell U xs) := hV0.inter (measurableSet_cell hU xs)
  have hAn : ∀ n, MeasurableSet (Vn n ∩ cell U (x n)) :=
    fun n => (hVn n).inter (measurableSet_cell hU (x n))
  have hfin : Fact (μ Ω < ∞) := ⟨hμΩ.lt_top⟩
  have hbound : Integrable (Ω.indicator fun _ => C) μ :=
    (integrable_indicator_iff hΩ).mpr (integrable_const C)
  have hlim := tendsto_integral_of_dominated_convergence (μ := μ) (Ω.indicator fun _ => C)
    (F := fun n y => (Vn n ∩ cell U (x n)).indicator (fun y => f (y - x n)) y)
    (f := fun y => (V0 ∩ cell U xs).indicator (fun y => f (y - xs)) y)
    (fun n => ((hf.comp (by fun_prop : Continuous fun y : E => y - x n)).measurable.indicator
      (hAn n)).aestronglyMeasurable)
    hbound
    (fun n => Filter.Eventually.of_forall fun y => by
      by_cases hy : y ∈ Vn n ∩ cell U (x n)
      · rw [Set.indicator_of_mem hy, Set.indicator_of_mem (hsub n hy.1), Real.norm_eq_abs]
        exact hC n y (hsub n hy.1)
      · rw [Set.indicator_of_notMem hy, norm_zero]
        exact Set.indicator_nonneg (fun _ _ => hC0) y)
    (by
      filter_upwards [ae_eventually_mem_iff μ hU0 hx hobs] with y hy
      exact tendsto_indicator_shift hf hx hy)
  simp only [integral_indicator hA0, integral_indicator (hAn _)] at hlim
  exact hlim

end Section3

/-- PROVED: Remark 3.4. The values 1, 1/2, 1, 1/2, ... are not eventually above 3/4,
so w(x*) = 1 is not below their liminf. -/
theorem remark_3_4 :
    ¬ ∀ᶠ n : ℕ in atTop, (3/4 : ℝ) < (if Even n then (1:ℝ) else 1/2) := by
  intro h
  obtain ⟨N, hN⟩ := eventually_atTop.mp h
  have h1 := hN (2 * N + 1) (by omega)
  have hodd : ¬ Even (2 * N + 1) := Nat.not_even_iff_odd.mpr ⟨N, rfl⟩
  norm_num [hodd] at h1

example : (volume (Ioo (0:ℝ) 1)).toReal = 1 := by
  rw [Real.volume_Ioo]; simp

example : (volume (Ioo (0:ℝ) (1/2))).toReal = 1/2 := by
  rw [Real.volume_Ioo]; simp

/-- PROVED: the estimate behind Proposition 3.7, for one component.
With F x = f (x - y), G x = f (x - z), A = E_i(y), B = E_i(z), L = Lip(f) |y - z| and
C = sup |f| this is |w_i(y) - w_i(z)| ≤ Lip(f) m(E_i(y)) |y - z| + sup|f| m(E_i(y) Δ E_i(z)). -/
theorem prop_3_7_core {α : Type*} [MeasurableSpace α] (μ : Measure α) {A B : Set α}
    (hA : MeasurableSet A) (hB : MeasurableSet B) (hμA : μ A ≠ ∞) (hμB : μ B ≠ ∞)
    {F G : α → ℝ} {L C : ℝ}
    (hFA : IntegrableOn F A μ) (hGA : IntegrableOn G A μ) (hGB : IntegrableOn G B μ)
    (hFG : ∀ x ∈ A, |F x - G x| ≤ L) (hG : ∀ x, |G x| ≤ C) :
    |∫ x in A, F x ∂μ - ∫ x in B, G x ∂μ|
      ≤ L * μ.real A + C * (μ.real (A \ B) + μ.real (B \ A)) := by
  have h1 : |∫ x in A, (F x - G x) ∂μ| ≤ L * μ.real A := by
    have h := norm_setIntegral_le_of_norm_le_const (μ := μ) (s := A)
      (f := fun x => F x - G x) hμA.lt_top
      (fun x hx => by rw [Real.norm_eq_abs]; exact hFG x hx)
    rwa [Real.norm_eq_abs] at h
  have h2 : |∫ x in A \ B, G x ∂μ| ≤ C * μ.real (A \ B) := by
    have h := norm_setIntegral_le_of_norm_le_const (μ := μ) (s := A \ B) (f := G)
      (lt_of_le_of_lt (measure_mono sdiff_subset) hμA.lt_top)
      (fun x _ => by rw [Real.norm_eq_abs]; exact hG x)
    rwa [Real.norm_eq_abs] at h
  have h3 : |∫ x in B \ A, G x ∂μ| ≤ C * μ.real (B \ A) := by
    have h := norm_setIntegral_le_of_norm_le_const (μ := μ) (s := B \ A) (f := G)
      (lt_of_le_of_lt (measure_mono sdiff_subset) hμB.lt_top)
      (fun x _ => by rw [Real.norm_eq_abs]; exact hG x)
    rwa [Real.norm_eq_abs] at h
  have eA : ∫ x in A, G x ∂μ = ∫ x in A ∩ B, G x ∂μ + ∫ x in A \ B, G x ∂μ :=
    (integral_inter_add_sdiff hB hGA).symm
  have eB : ∫ x in B, G x ∂μ = ∫ x in A ∩ B, G x ∂μ + ∫ x in B \ A, G x ∂μ := by
    rw [inter_comm]; exact (integral_inter_add_sdiff hA hGB).symm
  have eF : ∫ x in A, F x ∂μ = ∫ x in A, (F x - G x) ∂μ + ∫ x in A, G x ∂μ := by
    rw [integral_sub hFA hGA]; ring
  have e : ∫ x in A, F x ∂μ - ∫ x in B, G x ∂μ
      = ∫ x in A, (F x - G x) ∂μ + (∫ x in A \ B, G x ∂μ - ∫ x in B \ A, G x ∂μ) := by
    rw [eF, eA, eB]; ring
  rw [e]
  have t1 := abs_add_le (∫ x in A, (F x - G x) ∂μ)
    (∫ x in A \ B, G x ∂μ - ∫ x in B \ A, G x ∂μ)
  have t2 := abs_sub (∫ x in A \ B, G x ∂μ) (∫ x in B \ A, G x ∂μ)
  linarith

/-- PROVED: Remark 3.8. No constant M makes sqrt|x| ≤ M |x| near 0. -/
theorem remark_3_8 :
    ¬ ∃ M δ : ℝ, 0 < δ ∧ ∀ x : ℝ, |x| < δ → Real.sqrt |x| ≤ M * |x| := by
  rintro ⟨M, δ, hδ, h⟩
  have hK : 0 < |M| + 1 := by positivity
  have hMK : M ≤ |M| + 1 := by linarith [le_abs_self M]
  obtain ⟨t, htdef⟩ : ∃ t : ℝ, t = min (δ / 2) (1 / (4 * (|M| + 1) ^ 2)) := ⟨_, rfl⟩
  have htpos : 0 < t := by rw [htdef]; exact lt_min (by linarith) (by positivity)
  have ht1 : t ≤ δ / 2 := by rw [htdef]; exact min_le_left _ _
  have ht2 : t ≤ 1 / (4 * (|M| + 1) ^ 2) := by rw [htdef]; exact min_le_right _ _
  have habs : |t| = t := abs_of_pos htpos
  have h1 := h t (by rw [habs]; linarith)
  rw [habs] at h1
  obtain ⟨s, hsdef⟩ : ∃ s : ℝ, s = Real.sqrt t := ⟨_, rfl⟩
  rw [← hsdef] at h1
  have hspos : 0 < s := by rw [hsdef]; exact Real.sqrt_pos.mpr htpos
  have hss : s * s = t := by rw [hsdef]; exact Real.mul_self_sqrt htpos.le
  have h2 : s ≤ (|M| + 1) * (s * s) := by
    rw [hss]
    exact h1.trans (mul_le_mul_of_nonneg_right hMK htpos.le)
  have h3 : 1 ≤ (|M| + 1) * s := by
    by_contra hc
    rw [not_le] at hc
    nlinarith [mul_lt_mul_of_pos_right hc hspos]
  have h4 : t * (4 * (|M| + 1) ^ 2) ≤ 1 := by
    rwa [le_div_iff₀ (by positivity)] at ht2
  have h5 : (|M| + 1) * s * ((|M| + 1) * s) = (|M| + 1) ^ 2 * t := by rw [← hss]; ring
  nlinarith [mul_self_le_mul_self zero_le_one h3]

/-- PROVED: Proposition 3.9(i) (Hoelder). -/
theorem prop_3_9_i {α : Type*} [MeasurableSpace α] (μ : Measure α) {p q : ℝ}
    (hpq : p.HolderConjugate q) {f : α → ℝ} {S : Set α} (hS : MeasurableSet S)
    (hμS : μ S ≠ ∞) (hf : MemLp f (ENNReal.ofReal p) μ) :
    |∫ x in S, f x ∂μ| ≤ (∫ x, |f x| ^ p ∂μ) ^ (1 / p) * (μ.real S) ^ (1 / q) := by
  have hq0 : 0 < q := hpq.symm.pos
  have h1 : |∫ x in S, f x ∂μ| ≤ ∫ x, |f x| * S.indicator (fun _ => (1:ℝ)) x ∂μ := by
    rw [← integral_indicator hS]
    refine abs_integral_le_integral_abs.trans (le_of_eq ?_)
    refine integral_congr_ae (Filter.Eventually.of_forall fun x => ?_)
    by_cases hx : x ∈ S <;> simp [hx]
  have hind : MemLp (S.indicator fun _ => (1:ℝ)) (ENNReal.ofReal q) μ :=
    memLp_indicator_const _ hS.nullMeasurableSet 1 (Or.inr hμS)
  have h2 := integral_mul_le_Lp_mul_Lq_of_nonneg hpq (μ := μ) (f := fun x => |f x|)
    (g := S.indicator fun _ => (1:ℝ))
    (Filter.Eventually.of_forall fun x => abs_nonneg _)
    (Filter.Eventually.of_forall fun x => Set.indicator_nonneg (fun _ _ => zero_le_one) x)
    hf.abs hind
  have h3 : ∫ x, (S.indicator (fun _ => (1:ℝ)) x) ^ q ∂μ = μ.real S := by
    have e : (fun x => (S.indicator (fun _ => (1:ℝ)) x) ^ q) = S.indicator fun _ => (1:ℝ) := by
      funext x
      by_cases hx : x ∈ S <;> simp [hx, hq0.ne']
    rw [e, integral_indicator hS, setIntegral_const]
    simp
  rw [h3] at h2
  exact h1.trans h2

/-! ## Section 4.1: polygonal obstacles -/

/-- PROVED: core of Lemma 4.1. With r(t) = v - (y + t d), the cross product r(t) × d is constant. -/
theorem lemma_4_1_cross_const (v1 v2 y1 y2 d1 d2 t : ℝ) :
    (v1 - (y1 + t * d1)) * d2 - (v2 - (y2 + t * d2)) * d1
      = (v1 - y1) * d2 - (v2 - y2) * d1 := by ring

/-- PROVED: Lemma 4.1 without angles. r(s) × r(t) = (s - t) (r(0) × d), so the direction of
r(t) turns in one sense only. -/
theorem lemma_4_1_turning (v1 v2 y1 y2 d1 d2 s t : ℝ) :
    (v1 - (y1 + s * d1)) * (v2 - (y2 + t * d2)) - (v2 - (y2 + s * d2)) * (v1 - (y1 + t * d1))
      = (s - t) * ((v1 - y1) * d2 - (v2 - y2) * d1) := by ring

/-- PROVED: Proposition 4.3, given the conclusion of Lemma 4.2(a) for a.e. x. -/
theorem prop_4_3_of_lemma_4_2a {E : Type*} [PseudoMetricSpace E] [MeasurableSpace E]
    (μ : Measure E) {Vis : E → Set E} {xs : E}
    (h : ∀ᵐ x ∂μ, ∃ ρ > 0, ∀ y ∈ Metric.ball xs ρ, (x ∈ Vis y ↔ x ∈ Vis xs))
    {xn : ℕ → E} (hx : Tendsto xn atTop (𝓝 xs)) :
    ∀ᵐ x ∂μ, ∀ᶠ n in atTop, (x ∈ Vis (xn n) ↔ x ∈ Vis xs) := by
  filter_upwards [h] with x hx'
  obtain ⟨ρ, hρ, hc⟩ := hx'
  filter_upwards [hx.eventually (Metric.ball_mem_nhds xs hρ)] with n hn
  exact hc _ hn

/-- PROVED: the "elementary estimate" used in Proposition 4.4. -/
theorem unit_vector_estimate {F : Type*} [NormedAddCommGroup F] [NormedSpace ℝ F] {a b : F}
    (ha : a ≠ 0) (hb : b ≠ 0) :
    ‖‖a‖⁻¹ • a - ‖b‖⁻¹ • b‖ ≤ 2 * ‖a - b‖ / min ‖a‖ ‖b‖ := by
  have hna : 0 < ‖a‖ := norm_pos_iff.mpr ha
  have hnb : 0 < ‖b‖ := norm_pos_iff.mpr hb
  have hna' := hna.ne'
  have hnb' := hnb.ne'
  have key : ‖‖a‖⁻¹ • a - ‖b‖⁻¹ • b‖ ≤ 2 * ‖a - b‖ / ‖a‖ := by
    have e : ‖a‖⁻¹ • a - ‖b‖⁻¹ • b = ‖a‖⁻¹ • (a - b) + (‖a‖⁻¹ - ‖b‖⁻¹) • b := by
      rw [smul_sub, sub_smul]; abel
    rw [e]
    calc ‖‖a‖⁻¹ • (a - b) + (‖a‖⁻¹ - ‖b‖⁻¹) • b‖
        ≤ ‖‖a‖⁻¹ • (a - b)‖ + ‖(‖a‖⁻¹ - ‖b‖⁻¹) • b‖ := norm_add_le _ _
      _ = ‖a - b‖ / ‖a‖ + |‖a‖⁻¹ - ‖b‖⁻¹| * ‖b‖ := by
          rw [norm_smul, norm_smul, norm_inv, norm_norm, Real.norm_eq_abs]; ring
      _ = ‖a - b‖ / ‖a‖ + |‖b‖ - ‖a‖| / ‖a‖ := by
          have e2 : ‖a‖⁻¹ - ‖b‖⁻¹ = (‖b‖ - ‖a‖) / (‖a‖ * ‖b‖) := by field_simp
          rw [e2, abs_div, abs_of_pos (mul_pos hna hnb)]
          field_simp
      _ ≤ ‖a - b‖ / ‖a‖ + ‖a - b‖ / ‖a‖ := by
          gcongr
          rw [abs_sub_comm]
          exact abs_norm_sub_norm_le a b
      _ = 2 * ‖a - b‖ / ‖a‖ := by ring
  exact key.trans (div_le_div_of_nonneg_left (by positivity) (lt_min hna hnb) (min_le_left _ _))

/-- PROVED: an angle θ in [0, π] is at most π times its chord 2 sin(θ/2). -/
theorem chord_angle {θ : ℝ} (h0 : 0 ≤ θ) (hπ : θ ≤ Real.pi) :
    θ ≤ Real.pi * (2 * Real.sin (θ / 2)) := by
  have hpos := Real.pi_pos
  have h1 : 2 / Real.pi * (θ / 2) ≤ Real.sin (θ / 2) :=
    Real.mul_le_sin (by linarith) (by linarith)
  have h2 : θ = Real.pi * (2 / Real.pi * (θ / 2)) := by field_simp
  have h3 : 0 ≤ Real.sin (θ / 2) :=
    Real.sin_nonneg_of_nonneg_of_le_pi (by linarith) (by linarith)
  calc θ = Real.pi * (2 / Real.pi * (θ / 2)) := h2
    _ ≤ Real.pi * Real.sin (θ / 2) := mul_le_mul_of_nonneg_left h1 hpos.le
    _ ≤ Real.pi * (2 * Real.sin (θ / 2)) := by nlinarith [mul_nonneg hpos.le h3]

/-- PROVED: the constant of Proposition 4.4. M wedges of radius D and angle θ ≤ π c,
with c ≤ 2 d / r0 and r0 = d0 / 2, have total area at most (2 M π D^2 / d0) d. -/
theorem prop_4_4_constant {M D d d₀ θ c : ℝ} (hd₀ : 0 < d₀) (hM : 0 ≤ M)
    (hθ : θ ≤ Real.pi * c) (hc : c ≤ 2 * d / (d₀ / 2)) :
    M * (1 / 2 * D ^ 2 * θ) ≤ 2 * M * Real.pi * D ^ 2 / d₀ * d := by
  have hπ := Real.pi_pos
  have h1 : θ ≤ Real.pi * (2 * d / (d₀ / 2)) :=
    hθ.trans (mul_le_mul_of_nonneg_left hc hπ.le)
  have h2 : M * (1 / 2 * D ^ 2 * θ)
      ≤ M * (1 / 2 * D ^ 2 * (Real.pi * (2 * d / (d₀ / 2)))) := by gcongr
  refine h2.trans (le_of_eq ?_)
  field_simp

/-- PROVED: Lemma 4.5 is a special case of a Mathlib theorem. -/
theorem lemma_4_5 {s : Set (ℝ × ℝ)} (hs : MeasurableSet s) {Φ : ℝ × ℝ → ℝ × ℝ}
    {Φ' : ℝ × ℝ → (ℝ × ℝ) →L[ℝ] (ℝ × ℝ)}
    (h : ∀ x ∈ s, HasFDerivWithinAt Φ (Φ' x) s x) :
    volume (Φ '' s) ≤ ∫⁻ x in s, ENNReal.ofReal |(Φ' x).det| :=
  addHaar_image_le_lintegral_abs_det_fderiv volume hs h

theorem inter_symmDiff_subset {α : Type*} (A A' B B' : Set α) :
    symmDiff (A ∩ B) (A' ∩ B') ⊆ symmDiff A A' ∪ symmDiff B B' := by
  intro x hx
  simp only [Set.mem_symmDiff, Set.mem_inter_iff, Set.mem_union] at hx ⊢
  tauto

/-- PROVED: Corollary 4.7, given the bounds of Proposition 4.4 (a) and Lemma 4.6 (b). -/
theorem cor_4_7 {α : Type*} [MeasurableSpace α] (μ : Measure α) {A A' B B' : Set α}
    {a b : ℝ≥0∞} (h1 : μ (symmDiff A A') ≤ a) (h2 : μ (symmDiff B B') ≤ b) :
    μ (symmDiff (A ∩ B) (A' ∩ B')) ≤ a + b :=
  (measure_mono (inter_symmDiff_subset A A' B B')).trans
    ((measure_union_le _ _).trans (add_le_add h1 h2))

/-! ## Section 4.2: the examples -/

/-- PROVED: Example 4.1, α₂ = 28π/225 (the factor π is dropped on both sides). -/
theorem example_4_1_alpha2 : (1/15 : ℝ) * (1 - (3/4)^2) / (1 - (7/8)^2) = 28/225 := by norm_num

/-- PROVED: Example 4.1, the two obstacles remove the same area (uniform weight). -/
theorem example_4_1_uniform_equal (R : ℝ) :
    (Real.pi / 15) * ∫ r in (3/4 * R)..R, r = (28 * Real.pi / 225) * ∫ r in (7/8 * R)..R, r := by
  rw [integral_id, integral_id]; ring

theorem decay_radial_integral (R ρ : ℝ) (hR : R ≠ 0) :
    ∫ r in ρ..R, (1 - r / R) * r
      = R ^ 2 * ((1 - (ρ / R) ^ 2) / 2 - (1 - (ρ / R) ^ 3) / 3) := by
  have e : (fun r : ℝ => (1 - r / R) * r) = fun r => r - R⁻¹ * r ^ 2 := by
    funext r; field_simp
  rw [e, intervalIntegral.integral_sub (Continuous.intervalIntegrable (by fun_prop) _ _)
    (Continuous.intervalIntegrable (by fun_prop) _ _), integral_id,
    intervalIntegral.integral_const_mul, integral_pow]
  push_cast
  field_simp
  ring

/-- PROVED: Example 4.1, with the decay weight the two obstacles remove different mass
(π R^2 / 576 against 77 π R^2 / 86400), so W(x*; f_decay, O_1) ≠ W(x*; f_decay, O_2). -/
theorem example_4_1_masses_differ {R : ℝ} (hR : 0 < R) :
    (Real.pi / 15) * ∫ r in (3/4 * R)..R, (1 - r / R) * r ≠
      (28 * Real.pi / 225) * ∫ r in (7/8 * R)..R, (1 - r / R) * r := by
  rw [decay_radial_integral R _ hR.ne', decay_radial_integral R _ hR.ne']
  have e1 : 3/4 * R / R = 3/4 := by field_simp
  have e2 : 7/8 * R / R = 7/8 := by field_simp
  rw [e1, e2]
  have hπ := Real.pi_pos
  have hR2 : 0 < R ^ 2 := by positivity
  intro h
  nlinarith [mul_pos hπ hR2]

/-- The obstacle O_l of Example 4.1. -/
def sectorObstacle (R ρ θ₀ α : ℝ) : Set (ℝ × ℝ) :=
  {p | ∃ r θ : ℝ, ρ ≤ r ∧ r ≤ R ∧ |θ - θ₀| ≤ α / 2 ∧ p = (r * Real.cos θ, r * Real.sin θ)}

/-- U = B(0, R), which contains every cell U_i. -/
def openDisc (R : ℝ) : Set (ℝ × ℝ) := {p | p.1 ^ 2 + p.2 ^ 2 < R ^ 2}

/-- DISPROOF. Example 4.1 says O_1, O_2 ⊂ U_17. The obstacles contain points with r = R,
which are not in U = B(0, R), hence not in U_17. (A null set, harmless for the integrals.) -/
theorem example_4_1_obstacle_not_in_U {R ρ θ₀ α : ℝ} (hρ : ρ ≤ R) (hα : 0 ≤ α) :
    ¬ sectorObstacle R ρ θ₀ α ⊆ openDisc R := by
  intro h
  have hp : (R * Real.cos θ₀, R * Real.sin θ₀) ∈ sectorObstacle R ρ θ₀ α :=
    ⟨R, θ₀, hρ, le_refl R, by rw [sub_self, abs_zero]; linarith, rfl⟩
  have h1 : (R * Real.cos θ₀) ^ 2 + (R * Real.sin θ₀) ^ 2 < R ^ 2 := h hp
  have h2 : (R * Real.cos θ₀) ^ 2 + (R * Real.sin θ₀) ^ 2 = R ^ 2 := by
    rw [mul_pow, mul_pow, ← mul_add, Real.cos_sq_add_sin_sq, mul_one]
  linarith

/-- PROVED: cell 17 of the 3 × 8 grid is ring k = 3, sector j = 1. -/
example : (17 + 8 - 1) / 8 = 3 ∧ (17 - 1) % 8 + 1 = 1 := by decide

section Examples
variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- DISPROOF. Example 4.2 says: if diam(U_i) ≤ min dist(P_i, P_j) then U_i(x*) meets only the
polygon containing x*. Counterexample on the line: P₁ = [0,1], P₂ = [2,3], x* = 1,
U_i = [3/2, 2). Then diam U_i = 1/2 ≤ 1 but x* + U_i = [5/2, 3) lies inside P₂. -/
theorem example_4_2_diam_claim_false :
    ¬ ∀ (P₁ P₂ Uc : Set ℝ) (xs sep : ℝ), xs ∈ P₁ →
        (∀ a ∈ Uc, ∀ b ∈ Uc, dist a b ≤ sep) →
        (∀ p ∈ P₁, ∀ q ∈ P₂, sep ≤ dist p q) →
        Disjoint ((fun u => xs + u) '' Uc) P₂ := by
  intro h
  have h1 := h (Icc 0 1) (Icc 2 3) (Ico (3/2) 2) 1 1 (by norm_num)
    (by
      intro a ha b hb
      rw [Real.dist_eq, abs_le]
      constructor <;> linarith [ha.1, ha.2, hb.1, hb.2])
    (by
      intro p hp q hq
      rw [Real.dist_eq, abs_sub_comm, abs_of_nonneg (by linarith [hp.2, hq.1])]
      linarith [hp.2, hq.1])
  exact Set.disjoint_left.mp h1 ⟨7/4, by norm_num, rfl⟩ (by norm_num)

/-- PROVED: the corrected Example 4.2. The right hypothesis is on the radius of U
(every point of U has norm < R, and R ≤ the separation), as the paper uses later. -/
theorem example_4_2_correct {U P₁ P₂ : Set E} {xs : E} {R : ℝ} (hxs : xs ∈ P₁)
    (hU : ∀ u ∈ U, ‖u‖ < R) (hsep : ∀ p ∈ P₁, ∀ q ∈ P₂, R ≤ dist p q) :
    Disjoint ((fun u => xs + u) '' U) P₂ := by
  rw [Set.disjoint_left]
  rintro _ ⟨u, hu, rfl⟩ hq
  have h1 := hsep xs hxs _ hq
  rw [dist_eq_norm] at h1
  have h2 : ‖xs - (xs + u)‖ = ‖u‖ := by simp
  linarith [hU u hu]

/-- DISPROOF (inconsistency). Example 4.3 takes O disjoint from all polygons of Ω, but the
standing assumption is O ⊂ Ω. Together they force O = ∅. -/
theorem example_4_3_forces_empty {Ω O : Set E} (hO : O ⊆ Ω) (hd : Disjoint O Ω) : O = ∅ :=
  Set.not_nonempty_iff_eq_empty.mp fun ⟨_, hx⟩ => Set.disjoint_left.mp hd hx (hO hx)

theorem visSet_inter_ball {Ω O : Set E} {xs : E} {R : ℝ} (hd : Disjoint O (Metric.ball xs R)) :
    visSet Ω O xs ∩ Metric.ball xs R = Ω ∩ Metric.ball xs R := by
  ext x
  constructor
  · rintro ⟨hx, hb⟩
    exact ⟨hx.1, hb⟩
  · rintro ⟨hxΩ, hb⟩
    have hR : 0 < R := lt_of_le_of_lt dist_nonneg (Metric.mem_ball.mp hb)
    refine ⟨⟨hxΩ, fun l hl0 hl1 hmem => ?_⟩, hb⟩
    have hseg : l • xs + (1 - l) • x ∈ Metric.ball xs R :=
      (convex_ball xs R) (Metric.mem_ball_self hR) hb hl0.le (by linarith) (by ring)
    exact Set.disjoint_left.mp hd hmem hseg

/-- PROVED: the corrected Example 4.3. If the obstacle misses the ball B(x*, R), then inside
that ball V(x*) is the interior of Ω, so the descriptor is unchanged. -/
theorem example_4_3_correct {Ω O : Set E} {xs : E} {R : ℝ} (hd : Disjoint O (Metric.ball xs R)) :
    V Ω O xs ∩ Metric.ball xs R = interior Ω ∩ Metric.ball xs R := by
  unfold V
  rw [← Metric.isOpen_ball.interior_eq, ← interior_inter, ← interior_inter, visSet_inter_ball hd]

end Examples

/-- DISPROOF. Example 4.3 as written (O only disjoint from the buildings) is false.
Ω is an L-shaped building, x* = (1,3) one of its vertices, O a closed square in the
courtyard, disjoint from Ω. A whole open box B of the building is hidden from x*. -/
theorem example_4_3_counterexample :
    ∃ (Ω O B : Set (ℝ × ℝ)) (xs : ℝ × ℝ),
      xs ∈ Ω ∧ IsClosed O ∧ Disjoint O Ω ∧ IsOpen B ∧ B.Nonempty ∧ B ⊆ Ω ∧
        Disjoint B (V Ω O xs) := by
  refine ⟨Icc 0 1 ×ˢ Icc 0 3 ∪ Icc 0 3 ×ˢ Icc 0 1, Icc (3/2) (5/2) ×ˢ Icc (3/2) (5/2),
    Ioo (27/10) (28/10) ×ˢ Ioo (2/10) (3/10), (1, 3), ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · simp only [mem_union, mem_prod, mem_Icc]
    norm_num
  · exact isClosed_Icc.prod isClosed_Icc
  · rw [Set.disjoint_left]
    rintro ⟨a, b⟩ hO hΩ
    simp only [mem_prod, mem_Icc, mem_union] at hO hΩ
    rcases hΩ with h | h <;> linarith [hO.1.1, hO.2.1, h.1.2, h.2.2]
  · exact isOpen_Ioo.prod isOpen_Ioo
  · exact ⟨(11/4, 1/4), by simp only [mem_prod, mem_Ioo]; norm_num⟩
  · rintro ⟨a, b⟩ hB
    simp only [mem_prod, mem_Ioo, mem_Icc, mem_union] at hB ⊢
    right
    exact ⟨⟨by linarith [hB.1.1], by linarith [hB.1.2]⟩,
      ⟨by linarith [hB.2.1], by linarith [hB.2.2]⟩⟩
  · rw [Set.disjoint_left]
    rintro ⟨a, b⟩ hB hV
    simp only [mem_prod, mem_Ioo] at hB
    have hvis : (a, b) ∈ visSet _ _ _ := interior_subset hV
    refine hvis.2 (1/2) (by norm_num) (by norm_num) ?_
    simp only [Prod.smul_mk, Prod.mk_add_mk, smul_eq_mul, mem_prod, mem_Icc]
    exact ⟨⟨by linarith [hB.1.1], by linarith [hB.1.2]⟩,
      ⟨by linarith [hB.2.1], by linarith [hB.2.2]⟩⟩

/-! ## Section 4.2: internal consistency of the reported experiment -/

/-- DISPROOF. The text says N_θ = n · 2^k with n, k in {3,4,5}; Figure 4 shows n = 5 with
N_θ = 32. No admissible k gives 32. -/
theorem fig4_Ntheta_inconsistent : ∀ k ∈ ({3, 4, 5} : Finset ℕ), 5 * 2 ^ k ≠ 32 := by decide

/-- N_θ = 2^k with k = 5 does give the caption's 32 sectors and 160 cells. -/
example : 2 ^ 5 = 32 ∧ 5 * 32 = 160 := by decide

/-- Table 1, column "Ref. matches". -/
def table1Matches : List (List ℕ) :=
  [[1], [2], [1,3,4,8], [2,4,6,9], [4,5,6,8,9], [2,4,5,6,7], [2,5,6,7,8], [2,3,4,5,8], [1,4,5,9]]

/-- Table 1, column "Num Candidates". -/
def table1NumCand : List ℕ := [1, 3, 4, 4, 5, 5, 5, 5, 4]

/-- PROVED: the candidate counts of Table 1 average to the 4.00 of Table 2 (36 over 9 tests). -/
theorem table1_avg_matches_table2 : table1NumCand.sum = 4 * 9 := by decide

/-- DISPROOF. Row 2 of Table 1 lists one match but reports three candidates. -/
theorem table1_row2_inconsistent :
    table1Matches.map List.length = [1, 1, 4, 4, 5, 5, 5, 5, 4] ∧
      table1Matches.map List.length ≠ table1NumCand := by decide

/-- Table 2, entries times 100. -/
def table2 : List (List ℕ) := [[400, 344, 233], [333, 233, 133], [233, 133, 100]]

/-- PROVED: Table 2 decreases along every row and every column, as the text says. -/
theorem table2_rows_decreasing : ∀ row ∈ table2, row.Pairwise (· > ·) := by decide

theorem table2_cols_decreasing :
    ∀ j < 3, (table2.map (fun r => r[j]!)).Pairwise (· > ·) := by decide

/-! ## Section 5: eventual discrimination -/

section Section5

theorem setIntegral_le_of_cells {α : Type*} [MeasurableSpace α] (μ : Measure α) {U : Set α}
    {K : ℕ} {c : ℕ → Set α} (hmeas : ∀ i, MeasurableSet (c i))
    (hdisj : Set.PairwiseDisjoint (↑(Finset.range K)) c)
    (hcover : (⋃ i ∈ Finset.range K, c i) = U)
    {F G : α → ℝ} (hF : IntegrableOn F U μ) (hG : IntegrableOn G U μ)
    (h : ∀ i < K, ∫ x in c i, F x ∂μ ≤ ∫ x in c i, G x ∂μ) :
    ∫ x in U, F x ∂μ ≤ ∫ x in U, G x ∂μ := by
  have hsub : ∀ i ∈ Finset.range K, c i ⊆ U := fun i hi => by
    rw [← hcover]; exact Set.subset_iUnion₂ (s := fun i _ => c i) i hi
  have eF := integral_biUnion_finset (μ := μ) (f := F) (Finset.range K) (fun i _ => hmeas i) hdisj
    (fun i hi => hF.mono_set (hsub i hi))
  have eG := integral_biUnion_finset (μ := μ) (f := G) (Finset.range K) (fun i _ => hmeas i) hdisj
    (fun i hi => hG.mono_set (hsub i hi))
  rw [hcover] at eF eG
  rw [eF, eG]
  exact Finset.sum_le_sum fun i hi => h i (Finset.mem_range.mp hi)

/-- The quantitative heart of Section 5. If h has zero integral on every cell of a finite
partition of U and φ oscillates by at most ω on each cell, then
‖h‖₁ ≤ 2 ‖h - φ‖₁ + 2 ω m(U). -/
theorem key_partition_bound {α : Type*} [MeasurableSpace α] (μ : Measure α) {U : Set α}
    (hμU : μ U ≠ ∞) {K : ℕ} {c : ℕ → Set α} (hmeas : ∀ i, MeasurableSet (c i))
    (hdisj : Set.PairwiseDisjoint (↑(Finset.range K)) c)
    (hcover : (⋃ i ∈ Finset.range K, c i) = U)
    {h φ : α → ℝ} (hh : IntegrableOn h U μ) (hφ : IntegrableOn φ U μ)
    {ω : ℝ} (hosc : ∀ i < K, ∀ x ∈ c i, ∀ y ∈ c i, |φ x - φ y| ≤ ω)
    (hzero : ∀ i < K, ∫ x in c i, h x ∂μ = 0) :
    ∫ x in U, |h x| ∂μ ≤ 2 * ∫ x in U, |h x - φ x| ∂μ + 2 * ω * μ.real U := by
  have hU : MeasurableSet U := by
    rw [← hcover]; exact Finset.measurableSet_biUnion _ fun i _ => hmeas i
  have hsub : ∀ i < K, c i ⊆ U := fun i hi => by
    rw [← hcover]; exact Set.subset_iUnion₂ (s := fun i _ => c i) i (Finset.mem_range.mpr hi)
  have hfin : Fact (μ U < ∞) := ⟨hμU.lt_top⟩
  have hconstU : ∀ a : ℝ, IntegrableOn (fun _ => a) U μ := fun a => integrable_const a
  have hdiff : IntegrableOn (fun x => |h x - φ x|) U μ := (hh.sub hφ).abs
  have stepA : ∀ i < K, ∫ x in c i, |φ x| ∂μ ≤ ∫ x in c i, (|h x - φ x| + 2 * ω) ∂μ := by
    intro i hi
    have hφi : IntegrableOn φ (c i) μ := hφ.mono_set (hsub i hi)
    have hhi : IntegrableOn h (c i) μ := hh.mono_set (hsub i hi)
    have hci : ∀ a : ℝ, IntegrableOn (fun _ => a) (c i) μ :=
      fun a => (hconstU a).mono_set (hsub i hi)
    rcases (c i).eq_empty_or_nonempty with hemp | ⟨p, hp⟩
    · simp [hemp]
    · have b1 : ∫ x in c i, |φ x| ∂μ ≤ ∫ x in c i, (|φ p| + ω) ∂μ :=
        setIntegral_mono_on hφi.abs (hci _) (hmeas i) fun x hx => by
          have t1 := hosc i hi x hx p hp
          have t2 := abs_sub_abs_le_abs_sub (φ x) (φ p)
          linarith
      have e1 : ∫ x in c i, |φ p| ∂μ = |∫ x in c i, φ p ∂μ| := by
        rw [setIntegral_const, setIntegral_const, smul_eq_mul, smul_eq_mul, abs_mul,
          abs_of_nonneg measureReal_nonneg]
      have e2 : ∫ x in c i, φ p ∂μ
          = ∫ x in c i, φ x ∂μ + ∫ x in c i, (φ p - φ x) ∂μ := by
        rw [integral_sub (hci _) hφi]; ring
      have e3 : |∫ x in c i, (φ p - φ x) ∂μ| ≤ ∫ x in c i, ω ∂μ :=
        abs_integral_le_integral_abs.trans
          (setIntegral_mono_on ((hci _).sub hφi).abs (hci _) (hmeas i)
            fun x hx => hosc i hi p hp x hx)
      have b2 : ∫ x in c i, |φ p| ∂μ ≤ |∫ x in c i, φ x ∂μ| + ∫ x in c i, ω ∂μ := by
        rw [e1, e2]
        exact (abs_add_le _ _).trans (by linarith)
      have b3 : |∫ x in c i, φ x ∂μ| ≤ ∫ x in c i, |h x - φ x| ∂μ := by
        have e : ∫ x in c i, φ x ∂μ = -∫ x in c i, (h x - φ x) ∂μ := by
          rw [integral_sub hhi hφi, hzero i hi]; ring
        rw [e, abs_neg]
        exact abs_integral_le_integral_abs
      have s1 : ∫ x in c i, (|φ p| + ω) ∂μ = ∫ x in c i, |φ p| ∂μ + ∫ x in c i, ω ∂μ :=
        integral_add (hci _) (hci _)
      have s2 : ∫ x in c i, (|h x - φ x| + 2 * ω) ∂μ
          = ∫ x in c i, |h x - φ x| ∂μ + ∫ x in c i, (2 * ω) ∂μ :=
        integral_add (hhi.sub hφi).abs (hci _)
      have s3 : ∫ x in c i, (2 * ω) ∂μ = 2 * ∫ x in c i, ω ∂μ := by
        rw [setIntegral_const, setIntegral_const, smul_eq_mul, smul_eq_mul]; ring
      linarith
  have stepB : ∫ x in U, |φ x| ∂μ ≤ ∫ x in U, (|h x - φ x| + 2 * ω) ∂μ :=
    setIntegral_le_of_cells μ hmeas hdisj hcover hφ.abs (hdiff.add (hconstU _)) stepA
  have s4a : ∫ x in U, (|h x - φ x| + 2 * ω) ∂μ
      = ∫ x in U, |h x - φ x| ∂μ + ∫ x in U, (2 * ω) ∂μ :=
    integral_add hdiff (hconstU _)
  have s4b : ∫ x in U, (2 * ω) ∂μ = 2 * ω * μ.real U := by
    rw [setIntegral_const, smul_eq_mul]; ring
  have s5 : ∫ x in U, |h x| ∂μ ≤ ∫ x in U, (|h x - φ x| + |φ x|) ∂μ :=
    setIntegral_mono_on hh.abs (hdiff.add hφ.abs) hU fun x _ => by
      have t := abs_add_le (h x - φ x) (φ x)
      simpa using t
  have s6 : ∫ x in U, (|h x - φ x| + |φ x|) ∂μ
      = ∫ x in U, |h x - φ x| ∂μ + ∫ x in U, |φ x| ∂μ :=
    integral_add hdiff hφ.abs
  linarith

theorem integral_abs_sub_pos_of_ne {α : Type*} [MeasurableSpace α] (μ : Measure α) {U : Set α}
    (hU : MeasurableSet U) {g₁ g₂ : α → ℝ} (h₁ : IntegrableOn g₁ U μ) (h₂ : IntegrableOn g₂ U μ)
    (hne : μ ({x | g₁ x ≠ g₂ x} ∩ U) ≠ 0) :
    0 < ∫ x in U, |g₁ x - g₂ x| ∂μ := by
  have hint : IntegrableOn (fun x => |g₁ x - g₂ x|) U μ := (h₁.sub h₂).abs
  rw [integral_pos_iff_support_of_nonneg (fun x => abs_nonneg _) hint]
  have e : Function.support (fun x => |g₁ x - g₂ x|) = {x | g₁ x ≠ g₂ x} := by
    ext x; simp [sub_eq_zero]
  rw [e, Measure.restrict_apply' hU]
  exact pos_iff_ne_zero.mpr hne

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [FiniteDimensional ℝ E]
  [MeasurableSpace E] [BorelSpace E]

/-- PROVED: Corollary 5.5 (eventual discrimination). Two integrable shape densities on U that
differ on a set of positive measure have different cell integrals, for every partition of
the refining sequence from some index on. The cells of partition N are c N 0, ..., c N (K N - 1);
δ N bounds their diameters and tends to 0. The proof goes through the L¹ estimate above and
the density of compactly supported continuous functions, as in the paper's Theorem 5.4. -/
theorem cor_5_5 (μ : Measure E) [μ.Regular] {U : Set E} (hμU : μ U ≠ ∞) {g₁ g₂ : E → ℝ}
    (h₁ : IntegrableOn g₁ U μ) (h₂ : IntegrableOn g₂ U μ)
    (hne0 : μ ({x | g₁ x ≠ g₂ x} ∩ U) ≠ 0)
    (K : ℕ → ℕ) (c : ℕ → ℕ → Set E) (δ : ℕ → ℝ)
    (hmeas : ∀ N i, MeasurableSet (c N i))
    (hdisj : ∀ N, Set.PairwiseDisjoint (↑(Finset.range (K N))) (c N))
    (hcover : ∀ N, (⋃ i ∈ Finset.range (K N), c N i) = U)
    (hdiam : ∀ N, ∀ i < K N, ∀ x ∈ c N i, ∀ y ∈ c N i, dist x y ≤ δ N)
    (hδ : Tendsto δ atTop (𝓝 0)) :
    ∃ N₀, ∀ N ≥ N₀, ∃ i < K N, ∫ x in c N i, g₁ x ∂μ ≠ ∫ x in c N i, g₂ x ∂μ := by
  have hU : MeasurableSet U := by
    rw [← hcover 0]; exact Finset.measurableSet_biUnion _ fun i _ => hmeas 0 i
  have hne : 0 < ∫ x in U, |g₁ x - g₂ x| ∂μ := integral_abs_sub_pos_of_ne μ hU h₁ h₂ hne0
  obtain ⟨I, hI⟩ : ∃ I : ℝ, I = ∫ x in U, |g₁ x - g₂ x| ∂μ := ⟨_, rfl⟩
  rw [← hI] at hne
  have hh : IntegrableOn (fun x => g₁ x - g₂ x) U μ := h₁.sub h₂
  have hH : Integrable (U.indicator fun x => g₁ x - g₂ x) μ := hh.integrable_indicator hU
  obtain ⟨φ, hφs, hφle, hφc, hφi⟩ :=
    hH.exists_hasCompactSupport_integral_sub_le (ε := I / 8) (by linarith)
  have hφU : ∫ x in U, |(g₁ x - g₂ x) - φ x| ∂μ ≤ I / 8 := by
    have e : ∫ x in U, |(g₁ x - g₂ x) - φ x| ∂μ
        = ∫ x in U, ‖U.indicator (fun x => g₁ x - g₂ x) x - φ x‖ ∂μ :=
      setIntegral_congr_fun hU fun x hx => by
        simp [Set.indicator_of_mem hx, Real.norm_eq_abs]
    rw [e]
    exact (setIntegral_le_integral (hH.sub hφi).norm
      (Filter.Eventually.of_forall fun x => norm_nonneg _)).trans hφle
  have huc : UniformContinuous φ := hφs.uniformContinuous_of_continuous hφc
  obtain ⟨m, hm⟩ : ∃ m : ℝ, m = μ.real U := ⟨_, rfl⟩
  have hm0 : 0 ≤ m := by rw [hm]; exact measureReal_nonneg
  obtain ⟨ω, hωdef⟩ : ∃ ω : ℝ, ω = I / (8 * (m + 1)) := ⟨_, rfl⟩
  have hωpos : 0 < ω := by rw [hωdef]; exact div_pos hne (by positivity)
  have hωm : ω * (m + 1) = I / 8 := by rw [hωdef]; field_simp
  obtain ⟨δ₀, hδ₀, huc'⟩ := Metric.uniformContinuous_iff.mp huc ω hωpos
  obtain ⟨N₀, hN₀⟩ := eventually_atTop.mp (hδ.eventually (eventually_lt_nhds hδ₀))
  refine ⟨N₀, fun N hN => ?_⟩
  by_contra hcon
  have hcon' : ∀ i < K N, ∫ x in c N i, g₁ x ∂μ = ∫ x in c N i, g₂ x ∂μ := fun i hi => by
    by_contra hne'
    exact hcon ⟨i, hi, hne'⟩
  have hsubN : ∀ i < K N, c N i ⊆ U := fun i hi => by
    rw [← hcover N]
    exact Set.subset_iUnion₂ (s := fun i _ => c N i) i (Finset.mem_range.mpr hi)
  have hzero : ∀ i < K N, ∫ x in c N i, (g₁ x - g₂ x) ∂μ = 0 := fun i hi => by
    rw [integral_sub (h₁.mono_set (hsubN i hi)) (h₂.mono_set (hsubN i hi)), hcon' i hi, sub_self]
  have hosc : ∀ i < K N, ∀ x ∈ c N i, ∀ y ∈ c N i, |φ x - φ y| ≤ ω := fun i hi x hx y hy => by
    have hd : dist x y < δ₀ := lt_of_le_of_lt (hdiam N i hi x hx y hy) (hN₀ N hN)
    have t := huc' hd
    rw [Real.dist_eq] at t
    exact t.le
  have hb := key_partition_bound μ hμU (hmeas N) (hdisj N) (hcover N) hh hφi.integrableOn
    hosc hzero
  rw [← hI, ← hm] at hb
  nlinarith

end Section5

end Feature1

#print axioms Feature1.prop_3_3_real
#print axioms Feature1.prop_3_5
#print axioms Feature1.prop_3_7_core
#print axioms Feature1.prop_3_9_i
#print axioms Feature1.cor_5_5
#print axioms Feature1.V_not_subset_punctured
#print axioms Feature1.example_4_2_diam_claim_false
#print axioms Feature1.example_4_3_counterexample
