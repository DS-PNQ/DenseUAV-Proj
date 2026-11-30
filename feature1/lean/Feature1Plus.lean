/-
Feature 1+ : machine-checked statements behind the improved matcher for the shape vector
W(x*) (GPS-denied UAV localization).  Companion of Feature1.lean, which checks the paper itself.

Checked with Lean 4.36.0 + Mathlib v4.36.0 (commit fc4f59e5, project "mathlib-stable" on
live.lean-lang.org), 2026-11-18; also with Lean 4.37.0-nightly-2026-10-20 + Mathlib, 2026-11-17.

A. What a finite grid loses (Prop. B and C of phan_tich_ket_qua_inria_airs.tex, now in Lean)
     loss_identity, loss_equality   sum_i |int_{U_i} h| = int_U |h| - 2 sum_i min(a_i, b_i)
     coarse_le_L1                   every grid distance is at most the L1 scene distance
     refine_mono                    a finer grid never gives a smaller distance
     candidate_floor                the candidate set never drops below the L1 candidate set
B. The limit object: dense matching by symmetric difference
     dense_score                    m(A sdiff B) + 2 m(A inter B) = m(A) + m(B)   (one correlation)
     measure_symmDiff_triangle      the dense distance is a pseudo-metric
     dense_margin                   map separation > 2 * segmentation error  ==>  the true pose wins
     margin_of_triangle             same statement for any pseudo-distance (grid descriptors too)
C. Radial weights f(r) = (r/R)^p
     radial_pow_F1, radial_pow_F2   F1 = R/(p+1), F2 = R^2/(p+2)
     amp_pow, amp_decay             offset amplification R F1/F2 = (p+2)/(p+1); decay weight: 3
     amp_strictAnti, amp_gt_one     the factor decreases in p and stays above 1
D. Heading-free matching by sector shifts
     ringKey_shift, ringKey_le_dRot ring key is rotation invariant and never dismisses a true match
     fourier_norm_shift, fourierKey_le_dRot   same for the modulus of any character sum (DFT keys)
     dRot_comm, dRot_triangle, dRot_shift_right, dRot_shift_self   dRot is a rotation-invariant
                                    pseudo-metric
E. Multi-vertex pose voting
     vote_mode_near_truth           if no 2r-ball of votes holds as many outliers as there are
                                    inliers, the densest vote is within 3r of the true pose

NOT formalized here: Prop. E, F, G of the analysis (perimeter bounds; Lean only certifies the
constants F1/F2 that enter Prop. G), and every experimental number.
-/
import Mathlib

open MeasureTheory
open scoped ENNReal

set_option linter.unusedSectionVars false

noncomputable section

namespace Feature1Plus

/-! ## A. What a finite grid loses -/

theorem abs_sub_eq_add_sub_two_min (a b : ℝ) : |a - b| = a + b - 2 * min a b := by
  rcases le_total a b with h | h
  · rw [min_eq_left h, abs_of_nonpos (sub_nonpos.mpr h)]; ring
  · rw [min_eq_right h, abs_of_nonneg (sub_nonneg.mpr h)]; ring

/-- Loss identity, algebraic core. a i, b i are the masses of the positive and negative parts
of the scene difference in cell i. -/
theorem loss_identity {ι : Type*} (s : Finset ι) (a b : ι → ℝ) :
    ∑ i ∈ s, |a i - b i| = ∑ i ∈ s, (a i + b i) - 2 * ∑ i ∈ s, min (a i) (b i) := by
  rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun i _ => abs_sub_eq_add_sub_two_min _ _

/-- Refinement never decreases the descriptor distance. x k is the signed mass of the scene
difference in fine cell k, and π sends a fine cell to the coarse cell containing it. -/
theorem refine_mono {ι κ : Type*} [DecidableEq ι] (s : Finset ι) (t : Finset κ) (π : κ → ι)
    (hπ : ∀ k ∈ t, π k ∈ s) (x : κ → ℝ) :
    ∑ i ∈ s, |∑ k ∈ t.filter (fun k => π k = i), x k| ≤ ∑ k ∈ t, |x k| := by
  calc ∑ i ∈ s, |∑ k ∈ t.filter (fun k => π k = i), x k|
      ≤ ∑ i ∈ s, ∑ k ∈ t.filter (fun k => π k = i), |x k| :=
        Finset.sum_le_sum fun i _ => Finset.abs_sum_le_sum_abs _ _
    _ = ∑ k ∈ t, |x k| := Finset.sum_fiberwise_of_maps_to hπ _

section Loss
variable {α : Type*} [MeasurableSpace α]

/-- Every grid distance is at most the L1 distance of the two scenes (Prop. B(a)). -/
theorem coarse_le_L1 (μ : Measure α) {U : Set α} {K : ℕ} {c : ℕ → Set α}
    (hmeas : ∀ i, MeasurableSet (c i))
    (hdisj : Set.PairwiseDisjoint (↑(Finset.range K)) c)
    (hcover : (⋃ i ∈ Finset.range K, c i) = U)
    {h : α → ℝ} (hh : IntegrableOn h U μ) :
    ∑ i ∈ Finset.range K, |∫ x in c i, h x ∂μ| ≤ ∫ x in U, |h x| ∂μ := by
  have hsub : ∀ i ∈ Finset.range K, c i ⊆ U := fun i hi => by
    rw [← hcover]; exact Set.subset_iUnion₂ (s := fun i _ => c i) i hi
  have habs : IntegrableOn (fun x => |h x|) U μ := hh.abs
  have eU := integral_biUnion_finset (μ := μ) (f := fun x => |h x|) (Finset.range K)
    (fun i _ => hmeas i) hdisj (fun i hi => habs.mono_set (hsub i hi))
  rw [hcover] at eU
  rw [eU]
  exact Finset.sum_le_sum fun i _ => abs_integral_le_integral_abs

/-- Loss equality (Prop. B). With h = g_1 - g_2 the difference of two shape densities, the l1
distance of the two descriptors on a grid equals the L1 distance of the scenes minus twice the
mass that cancels inside the cells. -/
theorem loss_equality (μ : Measure α) {U : Set α} {K : ℕ} {c : ℕ → Set α}
    (hmeas : ∀ i, MeasurableSet (c i))
    (hdisj : Set.PairwiseDisjoint (↑(Finset.range K)) c)
    (hcover : (⋃ i ∈ Finset.range K, c i) = U)
    {h : α → ℝ} (hh : IntegrableOn h U μ) :
    ∑ i ∈ Finset.range K, |∫ x in c i, h x ∂μ|
      = ∫ x in U, |h x| ∂μ
        - 2 * ∑ i ∈ Finset.range K,
            min (∫ x in c i, max (h x) 0 ∂μ) (∫ x in c i, max (-h x) 0 ∂μ) := by
  have hsub : ∀ i ∈ Finset.range K, c i ⊆ U := fun i hi => by
    rw [← hcover]; exact Set.subset_iUnion₂ (s := fun i _ => c i) i hi
  have habs : IntegrableOn (fun x => |h x|) U μ := hh.abs
  have hp : IntegrableOn (fun x => max (h x) 0) U μ := hh.pos_part
  have hn : IntegrableOn (fun x => max (-h x) 0) U μ := hh.neg_part
  have e1 : ∀ i ∈ Finset.range K, ∫ x in c i, h x ∂μ
      = ∫ x in c i, max (h x) 0 ∂μ - ∫ x in c i, max (-h x) 0 ∂μ := fun i hi => by
    rw [← integral_sub (hp.mono_set (hsub i hi)) (hn.mono_set (hsub i hi))]
    refine integral_congr_ae (Filter.Eventually.of_forall fun x => ?_)
    show h x = max (h x) 0 - max (-h x) 0
    rcases le_total 0 (h x) with hx | hx
    · rw [max_eq_left hx, max_eq_right (neg_nonpos.mpr hx)]; ring
    · rw [max_eq_right hx, max_eq_left (neg_nonneg.mpr hx)]; ring
  have e2 : ∫ x in U, |h x| ∂μ
      = ∑ i ∈ Finset.range K,
          (∫ x in c i, max (h x) 0 ∂μ + ∫ x in c i, max (-h x) 0 ∂μ) := by
    have eU := integral_biUnion_finset (μ := μ) (f := fun x => |h x|) (Finset.range K)
      (fun i _ => hmeas i) hdisj (fun i hi => habs.mono_set (hsub i hi))
    rw [hcover] at eU
    rw [eU]
    refine Finset.sum_congr rfl fun i hi => ?_
    rw [← integral_add (hp.mono_set (hsub i hi)) (hn.mono_set (hsub i hi))]
    refine integral_congr_ae (Filter.Eventually.of_forall fun x => ?_)
    show |h x| = max (h x) 0 + max (-h x) 0
    rcases le_total 0 (h x) with hx | hx
    · rw [max_eq_left hx, max_eq_right (neg_nonpos.mpr hx), abs_of_nonneg hx]; ring
    · rw [max_eq_right hx, max_eq_left (neg_nonneg.mpr hx), abs_of_nonpos hx]; ring
  have e3 : ∑ i ∈ Finset.range K, |∫ x in c i, h x ∂μ|
      = ∑ i ∈ Finset.range K,
          |∫ x in c i, max (h x) 0 ∂μ - ∫ x in c i, max (-h x) 0 ∂μ| :=
    Finset.sum_congr rfl fun i hi => by rw [e1 i hi]
  rw [e3, e2]
  exact loss_identity (Finset.range K) (fun i => ∫ x in c i, max (h x) 0 ∂μ)
    (fun i => ∫ x in c i, max (-h x) 0 ∂μ)

end Loss

/-- Candidate floor (Prop. C(i)). DP b is the grid distance of building b to an exact query,
Dinf b its L1 scene distance, τM the slack. A building within the slack in L1 is a candidate
on every grid, so refining the grid cannot push the candidate count below that of L1. -/
theorem candidate_floor {β : Type*} (DP Dinf : β → ℝ) (τM : ℝ) (hle : ∀ b, DP b ≤ Dinf b) :
    {b | Dinf b ≤ τM} ⊆ {b | DP b ≤ 0 + τM} := fun b hb => by
  have hb' : Dinf b ≤ τM := hb
  show DP b ≤ 0 + τM
  rw [zero_add]
  exact (hle b).trans hb'

/-! ## B. The limit object: dense matching by symmetric difference -/

section Dense
variable {α : Type*} [MeasurableSpace α]

/-- The dense score needs one correlation: m(A sdiff B) is known from m(A), m(B), m(A inter B). -/
theorem dense_score (μ : Measure α) {A B : Set α} (hA : MeasurableSet A) (hB : MeasurableSet B) :
    μ (symmDiff A B) + 2 * μ (A ∩ B) = μ A + μ B := by
  have h1 : μ (symmDiff A B) = μ (A \ B) + μ (B \ A) := by
    have h := measure_union (μ := μ) (disjoint_sdiff_sdiff : Disjoint (A \ B) (B \ A)) (hB.diff hA)
    exact h
  have h2 : μ (A ∩ B) + μ (A \ B) = μ A := measure_inter_add_sdiff A hB
  have h3 : μ (B ∩ A) + μ (B \ A) = μ B := measure_inter_add_sdiff B hA
  rw [Set.inter_comm B A] at h3
  rw [h1, ← h2, ← h3]
  ring

theorem symmDiff_subset_union (A B C : Set α) :
    symmDiff A C ⊆ symmDiff A B ∪ symmDiff B C := by
  intro x hx
  simp only [Set.mem_symmDiff, Set.mem_union] at hx ⊢
  tauto

/-- The dense distance satisfies the triangle inequality. -/
theorem measure_symmDiff_triangle (μ : Measure α) (A B C : Set α) :
    μ (symmDiff A C) ≤ μ (symmDiff A B) + μ (symmDiff B C) :=
  (measure_mono (symmDiff_subset_union A B C)).trans (measure_union_le _ _)

/-- Identifiability margin for dense matching. P is the predicted mask, G the map seen from the
true pose, G' the map seen from a wrong pose. If the segmentation error m(P sdiff G) is at most ε
and the map differs from its wrong-pose copy by at least Δ > 2 ε, the true pose scores strictly
better than the wrong one. -/
theorem dense_margin (μ : Measure α) {P G G' : Set α} {ε Δ : ℝ≥0∞}
    (hseg : μ (symmDiff P G) ≤ ε) (hsep : Δ ≤ μ (symmDiff G G')) (hgap : 2 * ε < Δ) :
    μ (symmDiff P G) < μ (symmDiff P G') := by
  by_contra hcon
  rw [not_lt] at hcon
  have h1 : μ (symmDiff G G') ≤ μ (symmDiff G P) + μ (symmDiff P G') :=
    measure_symmDiff_triangle μ G P G'
  have h2 : μ (symmDiff G P) ≤ ε := by rw [symmDiff_comm]; exact hseg
  have h3 : μ (symmDiff G G') ≤ ε + ε := h1.trans (add_le_add h2 (hcon.trans hseg))
  have h4 : Δ ≤ 2 * ε := by rw [two_mul]; exact hsep.trans h3
  exact absurd hgap (not_lt.mpr h4)

end Dense

/-- The same margin for any symmetric distance with the triangle inequality, in particular the
l1 distance of grid descriptors (with its own, smaller, ε and Δ). -/
theorem margin_of_triangle {X : Type*} (d : X → X → ℝ) (hsymm : ∀ a b, d a b = d b a)
    (htri : ∀ a b c, d a c ≤ d a b + d b c) {p g g' : X} {ε Δ : ℝ}
    (hseg : d p g ≤ ε) (hsep : Δ ≤ d g g') (hgap : 2 * ε < Δ) : d p g < d p g' := by
  have h1 := htri g p g'
  rw [hsymm g p] at h1
  linarith

/-! ## C. Radial weights f(r) = (r/R)^p -/

/-- F1 = int_0^R f(r) dr for f(r) = (r/R)^p. -/
theorem radial_pow_F1 {R : ℝ} (hR : R ≠ 0) (p : ℕ) :
    ∫ r in (0:ℝ)..R, (r / R) ^ p = R / (p + 1) := by
  have hRp : R ^ p ≠ 0 := pow_ne_zero p hR
  have e : (fun r : ℝ => (r / R) ^ p) = fun r => (R ^ p)⁻¹ * r ^ p := by
    funext r; rw [div_pow, div_eq_inv_mul]
  rw [e, intervalIntegral.integral_const_mul, integral_pow, zero_pow (by omega : p + 1 ≠ 0),
    sub_zero, pow_succ R p, ← mul_div_assoc, ← mul_assoc, inv_mul_cancel₀ hRp, one_mul]

/-- F2 = int_0^R f(r) r dr for f(r) = (r/R)^p. -/
theorem radial_pow_F2 {R : ℝ} (hR : R ≠ 0) (p : ℕ) :
    ∫ r in (0:ℝ)..R, (r / R) ^ p * r = R ^ 2 / (p + 2) := by
  have hRp : R ^ p ≠ 0 := pow_ne_zero p hR
  have e : (fun r : ℝ => (r / R) ^ p * r) = fun r => (R ^ p)⁻¹ * r ^ (p + 1) := by
    funext r; rw [div_pow, div_eq_inv_mul, pow_succ r p, mul_assoc]
  have h2 : ((p + 1 : ℕ) : ℝ) + 1 = (p : ℝ) + 2 := by push_cast; ring
  rw [e, intervalIntegral.integral_const_mul, integral_pow, zero_pow (by omega : p + 1 + 1 ≠ 0),
    sub_zero, h2, pow_succ R (p + 1), pow_succ R p, ← mul_div_assoc, ← mul_assoc, ← mul_assoc,
    inv_mul_cancel₀ hRp, one_mul]
  ring

/-- Offset amplification of Prop. G: a vertex placed off the wall corner by s changes the
descriptor by a fraction s * F1 / (α F2) of its mass. For f(r) = (r/R)^p the factor R F1/F2 is
(p+2)/(p+1): 2 for the uniform weight (p = 0), 3/2 for f(r) = r/R (p = 1). -/
theorem amp_pow {R : ℝ} (hR : 0 < R) (p : ℕ) :
    R * (∫ r in (0:ℝ)..R, (r / R) ^ p) / (∫ r in (0:ℝ)..R, (r / R) ^ p * r)
      = ((p : ℝ) + 2) / (p + 1) := by
  rw [radial_pow_F1 hR.ne' p, radial_pow_F2 hR.ne' p]
  have h1 : ((p : ℝ) + 1) ≠ 0 := by positivity
  have h2 : ((p : ℝ) + 2) ≠ 0 := by positivity
  have hR' : R ≠ 0 := hR.ne'
  field_simp

theorem amp_uniform {R : ℝ} (hR : 0 < R) :
    R * (∫ r in (0:ℝ)..R, (r / R) ^ 0) / (∫ r in (0:ℝ)..R, (r / R) ^ 0 * r) = 2 := by
  rw [amp_pow hR 0]; norm_num

theorem amp_grow {R : ℝ} (hR : 0 < R) :
    R * (∫ r in (0:ℝ)..R, (r / R) ^ 1) / (∫ r in (0:ℝ)..R, (r / R) ^ 1 * r) = 3 / 2 := by
  rw [amp_pow hR 1]; norm_num

/-- The paper's decay weight f(r) = 1 - r/R has factor 3: it is the worst of the three. -/
theorem amp_decay {R : ℝ} (hR : 0 < R) :
    R * (∫ r in (0:ℝ)..R, (1 - r / R)) / (∫ r in (0:ℝ)..R, (1 - r / R) * r) = 3 := by
  have hR' : R ≠ 0 := hR.ne'
  have e1 : (fun r : ℝ => 1 - r / R) = fun r => 1 - R⁻¹ * r := by
    funext r; rw [div_eq_inv_mul]
  have e2 : (fun r : ℝ => (1 - r / R) * r) = fun r => r - R⁻¹ * r ^ 2 := by
    funext r; rw [div_eq_inv_mul]; ring
  have i1 : ∫ r in (0:ℝ)..R, (1 - r / R) = R / 2 := by
    rw [e1, intervalIntegral.integral_sub (Continuous.intervalIntegrable (by fun_prop) _ _)
      (Continuous.intervalIntegrable (by fun_prop) _ _), intervalIntegral.integral_const,
      intervalIntegral.integral_const_mul, integral_id, smul_eq_mul]
    field_simp; ring
  have i2 : ∫ r in (0:ℝ)..R, (1 - r / R) * r = R ^ 2 / 6 := by
    rw [e2, intervalIntegral.integral_sub (Continuous.intervalIntegrable (by fun_prop) _ _)
      (Continuous.intervalIntegrable (by fun_prop) _ _), integral_id,
      intervalIntegral.integral_const_mul, integral_pow]
    push_cast
    field_simp; ring
  rw [i1, i2]
  field_simp; ring

/-- The amplification factor strictly decreases with the exponent p ... -/
theorem amp_strictAnti (p : ℕ) : ((p : ℝ) + 3) / (p + 2) < ((p : ℝ) + 2) / (p + 1) := by
  have h1 : ((p : ℝ) + 1) ≠ 0 := by positivity
  have h2 : ((p : ℝ) + 2) ≠ 0 := by positivity
  have key : ((p : ℝ) + 2) / (p + 1) - ((p : ℝ) + 3) / (p + 2)
      = 1 / (((p : ℝ) + 1) * ((p : ℝ) + 2)) := by
    field_simp; ring
  have hpos : (0 : ℝ) < 1 / (((p : ℝ) + 1) * ((p : ℝ) + 2)) := by positivity
  linarith

/-- ... and never reaches 1: no radial weight of this family removes the offset error. -/
theorem amp_gt_one (p : ℕ) : (1 : ℝ) < ((p : ℝ) + 2) / (p + 1) := by
  have h1 : (0 : ℝ) < (p : ℝ) + 1 := by positivity
  rw [one_lt_div h1]
  linarith

/-! ## D. Heading-free matching by sector shifts -/

section Rotation
variable {ι : Type*} [Fintype ι] {n : ℕ} [NeZero n]

/-- Descriptor of the scene turned by s sectors: sector j of ring k reads the old sector j - s. -/
def shift (s : ZMod n) (a : ι → ZMod n → ℝ) : ι → ZMod n → ℝ := fun k j => a k (j - s)

/-- Ring key: total weight of each ring. -/
def ringKey (a : ι → ZMod n → ℝ) : ι → ℝ := fun k => ∑ j, a k j

/-- l1 distance of two descriptors (rings k, sectors j). -/
def l1 (a b : ι → ZMod n → ℝ) : ℝ := ∑ k, ∑ j, |a k j - b k j|

/-- Rotation-minimised distance: the best sector shift. -/
def dRot (a b : ι → ZMod n → ℝ) : ℝ :=
  Finset.univ.inf' Finset.univ_nonempty fun s : ZMod n => l1 a (shift s b)

theorem sum_shift (s : ZMod n) (g : ZMod n → ℝ) : ∑ j, g (j - s) = ∑ j, g j :=
  Fintype.sum_equiv (Equiv.subRight s) _ _ fun _ => rfl

theorem shift_shift (s t : ZMod n) (a : ι → ZMod n → ℝ) :
    shift s (shift t a) = shift (s + t) a := by
  funext k j
  show a k (j - s - t) = a k (j - (s + t))
  rw [sub_sub]

theorem shift_zero (a : ι → ZMod n → ℝ) : shift 0 a = a := by
  funext k j
  show a k (j - 0) = a k j
  rw [sub_zero]

/-- The ring key does not see rotations by whole sectors. -/
theorem ringKey_shift (s : ZMod n) (a : ι → ZMod n → ℝ) : ringKey (shift s a) = ringKey a :=
  funext fun k => sum_shift s (a k)

theorem l1_comm (a b : ι → ZMod n → ℝ) : l1 a b = l1 b a := by
  show ∑ k, ∑ j, |a k j - b k j| = ∑ k, ∑ j, |b k j - a k j|
  exact Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun j _ => abs_sub_comm _ _

theorem l1_nonneg (a b : ι → ZMod n → ℝ) : 0 ≤ l1 a b := by
  show 0 ≤ ∑ k, ∑ j, |a k j - b k j|
  exact Finset.sum_nonneg fun k _ => Finset.sum_nonneg fun j _ => abs_nonneg _

theorem l1_self (a : ι → ZMod n → ℝ) : l1 a a = 0 := by
  show ∑ k, ∑ j, |a k j - a k j| = 0
  exact Finset.sum_eq_zero fun k _ => Finset.sum_eq_zero fun j _ => by rw [sub_self, abs_zero]

theorem l1_triangle (a b c : ι → ZMod n → ℝ) : l1 a c ≤ l1 a b + l1 b c := by
  show ∑ k, ∑ j, |a k j - c k j|
    ≤ ∑ k, ∑ j, |a k j - b k j| + ∑ k, ∑ j, |b k j - c k j|
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun k _ => ?_
  rw [← Finset.sum_add_distrib]
  exact Finset.sum_le_sum fun j _ => abs_sub_le _ _ _

theorem l1_shift_shift (s : ZMod n) (a b : ι → ZMod n → ℝ) :
    l1 (shift s a) (shift s b) = l1 a b := by
  show ∑ k, ∑ j, |a k (j - s) - b k (j - s)| = ∑ k, ∑ j, |a k j - b k j|
  exact Finset.sum_congr rfl fun k _ => sum_shift s fun j => |a k j - b k j|

theorem l1_shift_swap (a b : ι → ZMod n → ℝ) (s : ZMod n) :
    l1 a (shift s b) = l1 b (shift (-s) a) := by
  have h := l1_shift_shift (-s) a (shift s b)
  rw [shift_shift, neg_add_cancel, shift_zero] at h
  rw [← h, l1_comm]

theorem dRot_le (a b : ι → ZMod n → ℝ) (s : ZMod n) : dRot a b ≤ l1 a (shift s b) :=
  Finset.inf'_le (fun s : ZMod n => l1 a (shift s b)) (Finset.mem_univ s)

theorem le_dRot {a b : ι → ZMod n → ℝ} {c : ℝ} (h : ∀ s : ZMod n, c ≤ l1 a (shift s b)) :
    c ≤ dRot a b :=
  Finset.le_inf' Finset.univ_nonempty _ fun s _ => h s

theorem dRot_nonneg (a b : ι → ZMod n → ℝ) : 0 ≤ dRot a b :=
  le_dRot fun _ => l1_nonneg _ _

/-- A scene turned by a whole number of sectors is matched with distance zero. -/
theorem dRot_shift_self (a : ι → ZMod n → ℝ) (s : ZMod n) : dRot (shift s a) a = 0 :=
  le_antisymm ((dRot_le (shift s a) a s).trans (le_of_eq (l1_self _))) (dRot_nonneg _ _)

/-- Turning the map descriptor does not change the distance. -/
theorem dRot_shift_right (a b : ι → ZMod n → ℝ) (t : ZMod n) :
    dRot a (shift t b) = dRot a b := by
  apply le_antisymm
  · refine le_dRot fun s => ?_
    have h := dRot_le a (shift t b) (s - t)
    rwa [shift_shift, sub_add_cancel] at h
  · refine le_dRot fun s => ?_
    have h := dRot_le a b (s + t)
    rwa [← shift_shift] at h

theorem dRot_comm (a b : ι → ZMod n → ℝ) : dRot a b = dRot b a := by
  apply le_antisymm
  · refine le_dRot fun s => ?_
    rw [l1_shift_swap]
    exact dRot_le a b (-s)
  · refine le_dRot fun s => ?_
    rw [l1_shift_swap]
    exact dRot_le b a (-s)

theorem dRot_triangle (a b c : ι → ZMod n → ℝ) : dRot a c ≤ dRot a b + dRot b c := by
  obtain ⟨s, -, hs⟩ := Finset.exists_mem_eq_inf' Finset.univ_nonempty
    fun s : ZMod n => l1 a (shift s b)
  obtain ⟨t, -, ht⟩ := Finset.exists_mem_eq_inf' Finset.univ_nonempty
    fun t : ZMod n => l1 b (shift t c)
  have h1 : dRot a b = l1 a (shift s b) := hs
  have h2 : dRot b c = l1 b (shift t c) := ht
  rw [h1, h2]
  calc dRot a c ≤ l1 a (shift (s + t) c) := dRot_le a c (s + t)
    _ ≤ l1 a (shift s b) + l1 (shift s b) (shift (s + t) c) := l1_triangle _ _ _
    _ = l1 a (shift s b) + l1 b (shift t c) := by rw [← shift_shift, l1_shift_shift]

theorem ringKey_le_l1_shift (a b : ι → ZMod n → ℝ) (s : ZMod n) :
    ∑ k, |ringKey a k - ringKey b k| ≤ l1 a (shift s b) := by
  show ∑ k, |(∑ j, a k j) - ∑ j, b k j| ≤ ∑ k, ∑ j, |a k j - b k (j - s)|
  refine Finset.sum_le_sum fun k _ => ?_
  have e : (∑ j, a k j) - ∑ j, b k j = ∑ j, (a k j - b k (j - s)) := by
    rw [Finset.sum_sub_distrib, sum_shift s (b k)]
  rw [e]
  exact Finset.abs_sum_le_sum_abs _ _

/-- No false dismissal: the ring-key distance is a lower bound of the rotation-minimised
distance, so pruning by ring key can never discard the best match. -/
theorem ringKey_le_dRot (a b : ι → ZMod n → ℝ) :
    ∑ k, |ringKey a k - ringKey b k| ≤ dRot a b :=
  le_dRot fun s => ringKey_le_l1_shift a b s

/-- A character sum over the sectors of one ring picks up a unit factor under a shift. -/
theorem fourier_shift (χ : ZMod n → ℂ) (hχ : ∀ i j, χ (i + j) = χ i * χ j) (s : ZMod n)
    (g : ZMod n → ℝ) :
    ∑ j, (g (j - s) : ℂ) * χ j = (∑ j, (g j : ℂ) * χ j) * χ s := by
  rw [Finset.sum_mul]
  refine Fintype.sum_equiv (Equiv.subRight s) _ _ fun j => ?_
  show (g (j - s) : ℂ) * χ j = (g (j - s) : ℂ) * χ (j - s) * χ s
  rw [mul_assoc, ← hχ, sub_add_cancel]

/-- The modulus of every character sum (every DFT coefficient) is rotation invariant. -/
theorem fourier_norm_shift (χ : ZMod n → ℂ) (hχ : ∀ i j, χ (i + j) = χ i * χ j) (s : ZMod n)
    (hs : ‖χ s‖ = 1) (g : ZMod n → ℝ) :
    ‖∑ j, (g (j - s) : ℂ) * χ j‖ = ‖∑ j, (g j : ℂ) * χ j‖ := by
  rw [fourier_shift χ hχ s g, norm_mul, hs, mul_one]

theorem fourier_key_le (χ : ZMod n → ℂ) (hχ : ∀ i j, χ (i + j) = χ i * χ j)
    (h1 : ∀ j, ‖χ j‖ = 1) (s : ZMod n) (a b : ZMod n → ℝ) :
    |‖∑ j, (a j : ℂ) * χ j‖ - ‖∑ j, (b j : ℂ) * χ j‖| ≤ ∑ j, |a j - b (j - s)| := by
  rw [← fourier_norm_shift χ hχ s (h1 s) b]
  refine (abs_norm_sub_norm_le _ _).trans ?_
  rw [← Finset.sum_sub_distrib]
  refine (norm_sum_le _ _).trans (le_of_eq (Finset.sum_congr rfl fun j _ => ?_))
  rw [← sub_mul, norm_mul, h1 j, mul_one, ← Complex.ofReal_sub, Complex.norm_real,
    Real.norm_eq_abs]

/-- No false dismissal for Fourier keys: choose any character per ring (for instance the DFT
frequency where the two rings differ most); the key distance is still a lower bound. -/
theorem fourierKey_le_dRot (χ : ι → ZMod n → ℂ) (hχ : ∀ k i j, χ k (i + j) = χ k i * χ k j)
    (h1 : ∀ k j, ‖χ k j‖ = 1) (a b : ι → ZMod n → ℝ) :
    ∑ k, |‖∑ j, (a k j : ℂ) * χ k j‖ - ‖∑ j, (b k j : ℂ) * χ k j‖| ≤ dRot a b :=
  le_dRot fun s => by
    show ∑ k, |‖∑ j, (a k j : ℂ) * χ k j‖ - ‖∑ j, (b k j : ℂ) * χ k j‖|
      ≤ ∑ k, ∑ j, |a k j - b k (j - s)|
    exact Finset.sum_le_sum fun k _ => fourier_key_le (χ k) (hχ k) (h1 k) s (a k) (b k)

end Rotation

/-! ## E. Multi-vertex pose voting -/

/-- Each matched vertex votes for a pose t i. An inlier is a vote within r of the true pose.
The winner is a vote with the most votes within 2r of it (hmax). If no 2r-ball around a vote
holds as many outliers as there are inliers (hinc), the winner is within 3r of the true pose. -/
theorem vote_mode_near_truth {E : Type*} [PseudoMetricSpace E] {ι : Type*}
    (votes : Finset ι) (t : ι → E) (tstar : E) (r : ℝ) (winner : ι) (hw : winner ∈ votes)
    (hmax : ∀ j ∈ votes, (votes.filter fun i => dist (t i) (t j) ≤ 2 * r).card
      ≤ (votes.filter fun i => dist (t i) (t winner) ≤ 2 * r).card)
    (hinc : ∀ j ∈ votes,
      (votes.filter fun i => r < dist (t i) tstar ∧ dist (t i) (t j) ≤ 2 * r).card
        < (votes.filter fun i => dist (t i) tstar ≤ r).card) :
    dist (t winner) tstar ≤ 3 * r := by
  by_contra hcon
  rw [not_le] at hcon
  have hIpos : 0 < (votes.filter fun i => dist (t i) tstar ≤ r).card :=
    lt_of_le_of_lt (Nat.zero_le _) (hinc winner hw)
  obtain ⟨j0, hj0⟩ := Finset.card_pos.mp hIpos
  have hj0v : j0 ∈ votes := (Finset.mem_filter.mp hj0).1
  have hj0r : dist (t j0) tstar ≤ r := (Finset.mem_filter.mp hj0).2
  have s1 : (votes.filter fun i => dist (t i) tstar ≤ r)
      ⊆ votes.filter fun i => dist (t i) (t j0) ≤ 2 * r := by
    intro i hi
    have hi' := Finset.mem_filter.mp hi
    refine Finset.mem_filter.mpr ⟨hi'.1, ?_⟩
    have htri := dist_triangle (t i) tstar (t j0)
    rw [dist_comm tstar (t j0)] at htri
    linarith [hi'.2]
  have s2 : (votes.filter fun i => dist (t i) (t winner) ≤ 2 * r)
      ⊆ votes.filter fun i => r < dist (t i) tstar ∧ dist (t i) (t winner) ≤ 2 * r := by
    intro i hi
    have hi' := Finset.mem_filter.mp hi
    refine Finset.mem_filter.mpr ⟨hi'.1, ?_, hi'.2⟩
    by_contra hle
    rw [not_lt] at hle
    have htri := dist_triangle (t winner) (t i) tstar
    rw [dist_comm (t winner) (t i)] at htri
    linarith [hi'.2]
  exact absurd ((Finset.card_le_card s1).trans ((hmax j0 hj0v).trans (Finset.card_le_card s2)))
    (not_le.mpr (hinc winner hw))

end Feature1Plus

#print axioms Feature1Plus.loss_equality
#print axioms Feature1Plus.coarse_le_L1
#print axioms Feature1Plus.dense_score
#print axioms Feature1Plus.dense_margin
#print axioms Feature1Plus.amp_pow
#print axioms Feature1Plus.amp_decay
#print axioms Feature1Plus.dRot_triangle
#print axioms Feature1Plus.fourierKey_le_dRot
#print axioms Feature1Plus.vote_mode_near_truth
