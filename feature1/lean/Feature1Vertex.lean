/-
Feature 1, vertex offset: machine-checked proof of Mệnh đề md:lech of cuoi_ky_3file/bao_cao_cuoi_ky.tex
("đỉnh lệch khỏi góc tường"), the step "a misplaced vertex changes the vector W" that
Feature1Plus.lean and Feature1PlusModel.lean leave open.

Checked with Lean 4.37.1 + Mathlib v4.37.1 (project "mathlib-stable" on live.lean-lang.org),
2026-12-22: 92 theorems, no errors, no warnings, axioms only propext, Classical.choice, Quot.sound.

Setting. Points of the plane are complex numbers. x is a wall corner whose two walls are longer than
R + |e|: inside the ball of radius R + |e| around x the house is a wedge of opening α in (0, π), or
the complement of such a wedge (reflex corner); α = π is a straight wall. W is computed at
x + e instead of x. n₁, n₂ are the unit normals of the walls, w_j = |e · n_j|, F1 = ∫₀ᴿ f, F2 = ∫₀ᴿ f(r) r dr.

  vertex_offset_upper     every grid:  ‖W(x+e) - W(x)‖₁ ≤ (w₁+w₂) F1 + C (w₁+w₂)²
  vertex_offset_ratio     the same divided by ‖W(x)‖₁ = α F2
  vertex_offset_ratio_reflex            ‖W(x)‖₁ = (2π - α) F2
  vertex_offset_ratio_one f ≡ 1:        ratio ≤ 2/(αR) (w + w²/(R sin α)), w = w₁+w₂
  vertex_offset_ratio_wall              α = π, C = M + L R
  vertex_offset_attained  grids of small mesh:  ‖W(x+e) - W(x)‖₁ ≥ (w₁+w₂) F1 - C' (w₁+w₂)² - η
  vertex_offset_attained_ringSector     the same on every Nr × Nt ring-sector grid, Nr, Nt ≥ N
  ringSector_eq, _grid, _mesh  the ring × sector cells partition the disc, diameter ≤ R/Nr + R Δθ
  true_in_K_nearest       offset ≤ ε and fewer than K other references within 2ε of the true one:
                          the true one is among the K nearest (half_gap_sharp: 2ε is the right factor)
  vertex_offset_K_nearest the two together
  vertex_offset_obstacles visibility: the wall term plus one term per obstacle edge
  visible_iff_polygon     the edges of a closed polygonal obstacle hide what the obstacle hides

C = M / σ + L R and C' = C + M, σ = sin α (σ = 1 for α = π), are explicit, so the O(|e|²) of the
text is a proved bound (w_j ≤ |e|, wall_le_norm). The weight only needs 0 ≤ f ≤ M and f(r) ≤ f(s) + L (r - s) for s ≤ r on
[0, R] (L = 0 for every nonincreasing f, f ≡ 1 and f_step included); the lower bound also needs
f(s) ≤ f(r) + L (r - s). "Grid" means any finite measurable partition of the disc.

NOT formalized: the midpoint rule used to compute W. "Visible" uses the closed segment, the paper the
open one and then the interior of the set. The obstacle term is an upper bound only; it
needs the vertex to stay on one side of the line of every edge, and its constant is not optimal. How
many references lie within 2ε is a property of the map, so it stays a hypothesis.
F1/F2 = 2/R (f ≡ 1) and 3/R (f_decay) are amp_uniform and amp_decay in Feature1Plus.lean.
-/
import Mathlib

open MeasureTheory Set
open scoped ENNReal

noncomputable section

namespace Feature1Vertex

/-! ## A. Wall coordinates -/

/-- Coordinates of y in the frame of a wall of direction β: re along the wall, im along its normal. -/
def fr (β : ℝ) (y : ℂ) : ℂ := (Circle.exp (-β) : ℂ) * y

theorem fr_re (β : ℝ) (y : ℂ) : (fr β y).re = Real.cos β * y.re + Real.sin β * y.im := by
  rw [fr, Circle.coe_exp, Complex.mul_re, Complex.exp_ofReal_mul_I_re,
    Complex.exp_ofReal_mul_I_im, Real.cos_neg, Real.sin_neg]
  ring

/-- im (fr β e) = e · n with n = (-sin β, cos β) the unit normal of the wall. -/
theorem fr_im (β : ℝ) (y : ℂ) : (fr β y).im = -Real.sin β * y.re + Real.cos β * y.im := by
  rw [fr, Circle.coe_exp, Complex.mul_im, Complex.exp_ofReal_mul_I_re,
    Complex.exp_ofReal_mul_I_im, Real.cos_neg, Real.sin_neg]
  ring

theorem fr_add (β : ℝ) (y z : ℂ) : fr β (y + z) = fr β y + fr β z := mul_add _ _ _

theorem norm_fr (β : ℝ) (y : ℂ) : ‖fr β y‖ = ‖y‖ := by
  rw [fr, norm_mul, Circle.norm_coe, one_mul]

theorem wall_le_norm (β : ℝ) (y : ℂ) : |(fr β y).im| ≤ ‖y‖ :=
  (Complex.abs_im_le_norm _).trans (norm_fr β y).le

theorem sqrt_fr (β : ℝ) (y : ℂ) : √((fr β y).re ^ 2 + (fr β y).im ^ 2) = ‖y‖ := by
  rw [← Complex.norm_eq_sqrt_sq_add_sq, norm_fr]

theorem second_im (β α : ℝ) (y : ℂ) :
    (fr (β + α) y).im = Real.cos α * (fr β y).im - Real.sin α * (fr β y).re := by
  rw [fr_im, fr_im, fr_re, Real.sin_add, Real.cos_add]; ring

theorem second_re (β α : ℝ) (y : ℂ) :
    (fr (β + α) y).re = Real.cos α * (fr β y).re + Real.sin α * (fr β y).im := by
  rw [fr_re, fr_im, fr_re, Real.sin_add, Real.cos_add]; ring

theorem first_im (β α : ℝ) (y : ℂ) :
    (fr β y).im = Real.cos α * (fr (β + α) y).im + Real.sin α * (fr (β + α) y).re := by
  rw [second_im, second_re]
  linear_combination (-(fr β y).im) * Real.sin_sq_add_cos_sq α

theorem mp_fr (β : ℝ) : MeasurePreserving (fr β) volume volume :=
  (rotation (Circle.exp (-β))).measurePreserving

theorem measurable_fr (β : ℝ) : Measurable (fr β) := (mp_fr β).measurable

/-- The house near a convex corner: opening α, walls of directions β and β + α. -/
def wedge (β α : ℝ) : Set ℂ := {y | 0 < (fr β y).im ∧ (fr (β + α) y).im < 0}

theorem measurableSet_wedge (β α : ℝ) : MeasurableSet (wedge β α) := by
  have h1 : MeasurableSet {y : ℂ | 0 < (fr β y).im} :=
    measurableSet_lt measurable_const (Complex.measurable_im.comp (measurable_fr β))
  have h2 : MeasurableSet {y : ℂ | (fr (β + α) y).im < 0} :=
    measurableSet_lt (Complex.measurable_im.comp (measurable_fr (β + α))) measurable_const
  exact h1.inter h2

/-- Integration in wall coordinates (rotation, then Fubini). -/
theorem lintegral_frame (β : ℝ) {G : ℝ × ℝ → ℝ≥0∞} (hG : Measurable G) :
    ∫⁻ y : ℂ, G ((fr β y).re, (fr β y).im) = ∫⁻ u : ℝ, ∫⁻ s : ℝ, G (s, u) := by
  have hm : Measurable fun p : ℂ => G (p.re, p.im) :=
    hG.comp (Complex.measurable_re.prodMk Complex.measurable_im)
  have h1 : ∫⁻ y : ℂ, G ((fr β y).re, (fr β y).im) = ∫⁻ p : ℂ, G (p.re, p.im) :=
    (mp_fr β).lintegral_comp hm
  have h2 : ∫⁻ p : ℂ, G (p.re, p.im) = ∫⁻ q : ℝ × ℝ, G q :=
    Complex.volume_preserving_equiv_real_prod.lintegral_comp hG
  rw [h1, h2, Measure.volume_eq_prod, lintegral_prod_symm' _ hG]

/-! ## B. Weighted mass of a strip along one wall -/

/-- Conditions on the radial weight, on [0, R] only. -/
structure Weight (f : ℝ → ℝ) (R M L : ℝ) : Prop where
  meas : Measurable f
  nonneg : ∀ r, 0 ≤ r → r ≤ R → 0 ≤ f r
  le : ∀ r, 0 ≤ r → r ≤ R → f r ≤ M
  up : ∀ s r, 0 ≤ s → s ≤ r → r ≤ R → f r ≤ f s + L * (r - s)

theorem Weight.M_nonneg {f : ℝ → ℝ} {R M L : ℝ} (h : Weight f R M L) (hR : 0 < R) : 0 ≤ M :=
  (h.nonneg 0 le_rfl hR.le).trans (h.le 0 le_rfl hR.le)

theorem Weight.integrableOn {f : ℝ → ℝ} {R M L : ℝ} (h : Weight f R M L) :
    IntegrableOn f (Ioc 0 R) volume := by
  refine Measure.integrableOn_of_bounded (M := M) (by simp) h.meas.aestronglyMeasurable ?_
  refine ae_restrict_of_forall_mem measurableSet_Ioc fun x hx => ?_
  rw [Real.norm_eq_abs, abs_of_nonneg (h.nonneg x hx.1.le hx.2)]
  exact h.le x hx.1.le hx.2

theorem sqrt_le_add_abs {s : ℝ} (u : ℝ) (hs : 0 ≤ s) : √(s ^ 2 + u ^ 2) ≤ s + |u| :=
  Real.sqrt_le_iff.mpr ⟨by positivity, by nlinarith [sq_abs u, abs_nonneg u]⟩

theorem le_sqrt_add (s u : ℝ) : s ≤ √(s ^ 2 + u ^ 2) :=
  Real.le_sqrt_of_sq_le (by nlinarith [sq_nonneg u])

/-- Strip: normal coordinate in J, along the wall from c on, inside the disc of radius R. -/
def strip (R : ℝ) (J : Set ℝ) (c : ℝ) : Set (ℝ × ℝ) :=
  {z | z.2 ∈ J ∧ c < z.1 ∧ √(z.1 ^ 2 + z.2 ^ 2) < R}

def ker (f : ℝ → ℝ) (R : ℝ) (J : Set ℝ) (c : ℝ) : ℝ × ℝ → ℝ≥0∞ :=
  (strip R J c).indicator fun z => ENNReal.ofReal (f √(z.1 ^ 2 + z.2 ^ 2))

theorem measurable_radius : Measurable fun z : ℝ × ℝ => √(z.1 ^ 2 + z.2 ^ 2) :=
  ((measurable_fst.pow_const 2).add (measurable_snd.pow_const 2)).sqrt

theorem measurable_ker {f : ℝ → ℝ} (hf : Measurable f) (R : ℝ) {J : Set ℝ} (hJ : MeasurableSet J)
    (c : ℝ) : Measurable (ker f R J c) := by
  refine (ENNReal.measurable_ofReal.comp (hf.comp measurable_radius)).indicator ?_
  exact (measurable_snd hJ).inter ((measurableSet_lt measurable_const measurable_fst).inter
    (measurableSet_lt measurable_radius measurable_const))

theorem strip_upper {f : ℝ → ℝ} {R M L w δ : ℝ} (h : Weight f R M L) (hR : 0 < R) (hL : 0 ≤ L)
    (hw : 0 ≤ w) (hδ : 0 ≤ δ) {J : Set ℝ} (hJm : MeasurableSet J) (hJ : ∀ u ∈ J, |u| ≤ w)
    (hJv : volume J = ENNReal.ofReal w) :
    ∫⁻ u : ℝ, ∫⁻ s : ℝ, ker f R J (-δ) (s, u)
      ≤ ENNReal.ofReal (w * (M * δ + ((∫ r in (0 : ℝ)..R, f r) + L * w * R))) := by
  have hM := h.M_nonneg hR
  have hF : 0 ≤ ∫ r in (0 : ℝ)..R, f r :=
    intervalIntegral.integral_nonneg hR.le fun r hr => h.nonneg r hr.1 hr.2
  have hLw : 0 ≤ L * w := mul_nonneg hL hw
  have inner : ∀ u ∈ J, ∫⁻ s : ℝ, ker f R J (-δ) (s, u)
      ≤ ENNReal.ofReal (M * δ + ((∫ r in (0 : ℝ)..R, f r) + L * w * R)) := by
    intro u hu
    have hpt : ∀ s : ℝ, ker f R J (-δ) (s, u)
        ≤ (Ioc (-δ) 0).indicator (fun _ => ENNReal.ofReal M) s
          + (Ioc 0 R).indicator (fun s => ENNReal.ofReal (f s + L * w)) s := by
      intro s
      by_cases hs : (s, u) ∈ strip R J (-δ)
      · rw [ker, indicator_of_mem hs]
        obtain ⟨_, h2, h3⟩ := hs
        simp only at h2 h3 ⊢
        rcases le_or_gt s 0 with h0 | h0
        · rw [indicator_of_mem (show s ∈ Ioc (-δ) 0 from ⟨h2, h0⟩)]
          exact le_add_right (ENNReal.ofReal_le_ofReal (h.le _ (Real.sqrt_nonneg _) h3.le))
        · have hsR : s ≤ R := (le_sqrt_add s u).trans h3.le
          rw [indicator_of_mem (show s ∈ Ioc 0 R from ⟨h0, hsR⟩)]
          refine le_add_left (ENNReal.ofReal_le_ofReal ?_)
          have t1 := h.up s _ h0.le (le_sqrt_add s u) h3.le
          have t2 := sqrt_le_add_abs u h0.le
          have t3 := hJ u hu
          have t4 : L * (√(s ^ 2 + u ^ 2) - s) ≤ L * w := mul_le_mul_of_nonneg_left (by linarith) hL
          linarith
      · rw [ker, indicator_of_notMem hs]; exact zero_le
    have hint : IntegrableOn (fun s => f s + L * w) (Ioc 0 R) volume :=
      h.integrableOn.add (integrableOn_const (by simp))
    have e1 : ∫ s in Ioc 0 R, (f s + L * w) = (∫ r in (0 : ℝ)..R, f r) + L * w * R := by
      rw [integral_add h.integrableOn (integrableOn_const (by simp)),
        intervalIntegral.integral_of_le hR.le, setIntegral_const]
      simp [hR.le]; ring
    have e2 : ∫⁻ s in Ioc 0 R, ENNReal.ofReal (f s + L * w)
        = ENNReal.ofReal ((∫ r in (0 : ℝ)..R, f r) + L * w * R) := by
      rw [← e1]
      refine (ofReal_integral_eq_lintegral_ofReal hint ?_).symm
      exact ae_restrict_of_forall_mem measurableSet_Ioc fun s hs =>
        add_nonneg (h.nonneg s hs.1.le hs.2) hLw
    refine (lintegral_mono hpt).trans (le_of_eq ?_)
    rw [lintegral_add_left (measurable_const.indicator measurableSet_Ioc),
      lintegral_indicator measurableSet_Ioc, lintegral_indicator measurableSet_Ioc, e2,
      setLIntegral_const, Real.volume_Ioc, ← ENNReal.ofReal_mul hM, sub_neg_eq_add, zero_add,
      ENNReal.ofReal_add (mul_nonneg hM hδ) (by positivity)]
  have outer : ∀ u : ℝ, ∫⁻ s : ℝ, ker f R J (-δ) (s, u)
      ≤ J.indicator
        (fun _ => ENNReal.ofReal (M * δ + ((∫ r in (0 : ℝ)..R, f r) + L * w * R))) u := by
    intro u
    by_cases hu : u ∈ J
    · rw [indicator_of_mem hu]; exact inner u hu
    · rw [indicator_of_notMem hu]
      refine le_of_eq ((lintegral_congr fun s => ?_).trans lintegral_zero)
      exact indicator_of_notMem (fun hs : (s, u) ∈ strip R J (-δ) => hu hs.1) _
  refine (lintegral_mono outer).trans (le_of_eq ?_)
  rw [lintegral_indicator hJm, setLIntegral_const, hJv, mul_comm, ← ENNReal.ofReal_mul hw]

theorem strip_lower {f : ℝ → ℝ} {R M L w δ : ℝ} (h : Weight f R M L) (hR : 0 < R) (hL : 0 ≤ L)
    (hlow : ∀ s r, 0 ≤ s → s ≤ r → r ≤ R → f s ≤ f r + L * (r - s))
    (hw : 0 ≤ w) (hδ : 0 ≤ δ) {J : Set ℝ} (hJm : MeasurableSet J) (hJ : ∀ u ∈ J, |u| < w)
    (hJv : volume J = ENNReal.ofReal w) :
    ENNReal.ofReal (w * ((∫ r in (0 : ℝ)..R, f r) - (M * δ + M * w + L * w * R)))
      ≤ ∫⁻ u : ℝ, ∫⁻ s : ℝ, ker f R J δ (s, u) := by
  have hM := h.M_nonneg hR
  have hLw : 0 ≤ L * w := mul_nonneg hL hw
  have inner : ∀ u ∈ J, ENNReal.ofReal ((∫ r in (0 : ℝ)..R, f r) - (M * δ + M * w + L * w * R))
      ≤ ∫⁻ s : ℝ, ker f R J δ (s, u) := by
    intro u hu
    have hkm : Measurable fun s : ℝ => ker f R J δ (s, u) :=
      (measurable_ker h.meas R hJm δ).comp measurable_prodMk_right
    have hpt : ∀ s : ℝ, (Ioc 0 R).indicator (fun s => ENNReal.ofReal (f s)) s
        ≤ ker f R J δ (s, u) + ((Ioc 0 δ).indicator (fun _ => ENNReal.ofReal M) s
          + ((Ioc (R - w) R).indicator (fun _ => ENNReal.ofReal M) s
            + (Ioc 0 R).indicator (fun _ => ENNReal.ofReal (L * w)) s)) := by
      intro s
      by_cases hs : s ∈ Ioc 0 R
      · have hfM : ENNReal.ofReal (f s) ≤ ENNReal.ofReal M :=
          ENNReal.ofReal_le_ofReal (h.le s hs.1.le hs.2)
        rw [indicator_of_mem hs, indicator_of_mem hs]
        by_cases h1 : s ≤ δ
        · rw [indicator_of_mem (show s ∈ Ioc 0 δ from ⟨hs.1, h1⟩)]
          exact le_add_left (le_add_right hfM)
        by_cases h2 : R - w < s
        · rw [indicator_of_mem (show s ∈ Ioc (R - w) R from ⟨h2, hs.2⟩)]
          exact le_add_left (le_add_left (le_add_right hfM))
        have t2 := sqrt_le_add_abs u hs.1.le
        have t3 := hJ u hu
        have hlt : √(s ^ 2 + u ^ 2) < R := by linarith [not_lt.mp h2]
        have hmem : (s, u) ∈ strip R J δ := ⟨hu, not_le.mp h1, hlt⟩
        rw [ker, indicator_of_mem hmem]
        have t1 := hlow s _ hs.1.le (le_sqrt_add s u) hlt.le
        have t4 : L * (√(s ^ 2 + u ^ 2) - s) ≤ L * w := mul_le_mul_of_nonneg_left (by linarith) hL
        calc ENNReal.ofReal (f s) ≤ ENNReal.ofReal (f √(s ^ 2 + u ^ 2) + L * w) :=
              ENNReal.ofReal_le_ofReal (by linarith)
          _ ≤ ENNReal.ofReal (f √(s ^ 2 + u ^ 2)) + ENNReal.ofReal (L * w) := ENNReal.ofReal_add_le
          _ ≤ _ := add_le_add le_rfl (le_add_left (le_add_left le_rfl))
      · rw [indicator_of_notMem hs]; exact zero_le
    have e1 : ENNReal.ofReal (∫ r in (0 : ℝ)..R, f r)
        = ∫⁻ s : ℝ, (Ioc 0 R).indicator (fun s => ENNReal.ofReal (f s)) s := by
      rw [lintegral_indicator measurableSet_Ioc, intervalIntegral.integral_of_le hR.le]
      exact ofReal_integral_eq_lintegral_ofReal h.integrableOn
        (ae_restrict_of_forall_mem measurableSet_Ioc fun s hs => h.nonneg s hs.1.le hs.2)
    have key : ENNReal.ofReal (∫ r in (0 : ℝ)..R, f r)
        ≤ (∫⁻ s : ℝ, ker f R J δ (s, u)) + ENNReal.ofReal (M * δ + M * w + L * w * R) := by
      rw [e1]
      refine (lintegral_mono hpt).trans (le_of_eq ?_)
      rw [lintegral_add_left hkm,
        lintegral_add_left (measurable_const.indicator measurableSet_Ioc),
        lintegral_add_left (measurable_const.indicator measurableSet_Ioc),
        lintegral_indicator measurableSet_Ioc, lintegral_indicator measurableSet_Ioc,
        lintegral_indicator measurableSet_Ioc, setLIntegral_const, setLIntegral_const,
        setLIntegral_const, Real.volume_Ioc, Real.volume_Ioc, Real.volume_Ioc,
        ← ENNReal.ofReal_mul hM, ← ENNReal.ofReal_mul hM, ← ENNReal.ofReal_mul hLw, sub_zero,
        sub_zero, sub_sub_cancel, ENNReal.ofReal_add (by positivity) (by positivity),
        ENNReal.ofReal_add (by positivity) (by positivity), add_assoc]
    rw [ENNReal.ofReal_sub _ (by positivity)]
    exact tsub_le_iff_right.mpr key
  have outer : ∀ u : ℝ, J.indicator (fun _ => ENNReal.ofReal
      ((∫ r in (0 : ℝ)..R, f r) - (M * δ + M * w + L * w * R))) u
      ≤ ∫⁻ s : ℝ, ker f R J δ (s, u) := by
    intro u
    by_cases hu : u ∈ J
    · rw [indicator_of_mem hu]; exact inner u hu
    · rw [indicator_of_notMem hu]; exact zero_le
  refine le_trans (le_of_eq ?_) (lintegral_mono outer)
  rw [lintegral_indicator hJm, setLIntegral_const, hJv, mul_comm, ENNReal.ofReal_mul' hw]

/-! ## C. The two scenes differ in two strips -/

/-- Points of the disc seen as house by one of the two scenes only. -/
def diffSet (R β α : ℝ) (e : ℂ) : Set ℂ :=
  {y | ‖y‖ < R ∧ ¬(y + e ∈ wedge β α ↔ y ∈ wedge β α)}

theorem ker_fr (f : ℝ → ℝ) (R : ℝ) (J : Set ℝ) (c β : ℝ) (y : ℂ)
    (h1 : (fr β y).im ∈ J) (h2 : c < (fr β y).re) (h3 : ‖y‖ < R) :
    ker f R J c ((fr β y).re, (fr β y).im) = ENNReal.ofReal (f ‖y‖) := by
  have hm : ((fr β y).re, (fr β y).im) ∈ strip R J c := ⟨h1, h2, by simpa only [sqrt_fr] using h3⟩
  rw [ker, indicator_of_mem hm]
  simp only [sqrt_fr]

/-- Every point where the scenes differ lies in the strip of wall 1 or in the strip of wall 2,
and at most (w₁+w₂)/sin α behind the corner. -/
theorem diffSet_cover {β α : ℝ} (hα : 0 < Real.sin α) (e y : ℂ)
    (hy : ¬(y + e ∈ wedge β α ↔ y ∈ wedge β α)) :
    ((fr β y).im ∈ uIcc 0 (-(fr β e).im)
        ∧ -((|(fr β e).im| + |(fr (β + α) e).im|) / Real.sin α) < (fr β y).re) ∨
      ((fr (β + α) y).im ∈ uIcc 0 (-(fr (β + α) e).im)
        ∧ -((|(fr β e).im| + |(fr (β + α) e).im|) / Real.sin α) < (fr (β + α) y).re) := by
  have h1 := second_im β α y
  have h2 := first_im β α y
  simp only [wedge, mem_ofPred_eq, fr_add, Complex.add_im] at hy
  generalize (fr β y).im = p at *
  generalize (fr (β + α) y).im = q at *
  generalize (fr β y).re = s at *
  generalize (fr (β + α) y).re = t at *
  generalize (fr β e).im = a at *
  generalize (fr (β + α) e).im = b at *
  have hc := abs_le.mp (Real.abs_cos_le_one α)
  have ha := abs_le.mp (le_refl |a|)
  have hb := abs_le.mp (le_refl |b|)
  have back1 : p ∈ uIcc 0 (-a) → q < |b| → -((|a| + |b|) / Real.sin α) < s := by
    intro hp hq
    have hpa : |p| ≤ |a| := by simpa using abs_sub_left_of_mem_uIcc hp
    have : |Real.cos α * p| ≤ |a| := by
      rw [abs_mul]; nlinarith [abs_nonneg p, Real.abs_cos_le_one α, abs_nonneg (Real.cos α)]
    rw [← neg_div, div_lt_iff₀ hα]
    linarith [(abs_le.mp this).1]
  have back2 : q ∈ uIcc 0 (-b) → -|a| < p → -((|a| + |b|) / Real.sin α) < t := by
    intro hq hp
    have hqb : |q| ≤ |b| := by simpa using abs_sub_left_of_mem_uIcc hq
    have : |Real.cos α * q| ≤ |b| := by
      rw [abs_mul]; nlinarith [abs_nonneg q, Real.abs_cos_le_one α, abs_nonneg (Real.cos α)]
    rw [← neg_div, div_lt_iff₀ hα]
    linarith [(abs_le.mp this).2]
  by_cases hin : 0 < p ∧ q < 0
  · have hout : ¬(0 < p + a ∧ q + b < 0) := fun hh => hy ⟨fun _ => hin, fun _ => hh⟩
    by_cases hpa : 0 < p + a
    · have hqb : 0 ≤ q + b := not_lt.mp fun hh => hout ⟨hpa, hh⟩
      have hm : q ∈ uIcc 0 (-b) := mem_uIcc.mpr (Or.inr ⟨by linarith, hin.2.le⟩)
      exact Or.inr ⟨hm, back2 hm (by linarith [abs_nonneg a, hin.1])⟩
    · have hm : p ∈ uIcc 0 (-a) := mem_uIcc.mpr (Or.inl ⟨hin.1.le, by linarith⟩)
      exact Or.inl ⟨hm, back1 hm (by linarith [abs_nonneg b, hin.2])⟩
  · have hout : 0 < p + a ∧ q + b < 0 := by
      by_contra hh
      exact hy ⟨fun h => absurd h hh, fun h => absurd h hin⟩
    by_cases hp : 0 < p
    · have hq : 0 ≤ q := not_lt.mp fun hh => hin ⟨hp, hh⟩
      have hm : q ∈ uIcc 0 (-b) := mem_uIcc.mpr (Or.inl ⟨hq, by linarith [hout.2]⟩)
      exact Or.inr ⟨hm, back2 hm (by linarith [abs_nonneg a])⟩
    · have hm : p ∈ uIcc 0 (-a) := mem_uIcc.mpr (Or.inr ⟨by linarith [hout.1], not_lt.mp hp⟩)
      exact Or.inl ⟨hm, back1 hm (by linarith [hout.2, hb.1])⟩

/-- Past (w₁+w₂)/sin α the strip of wall 1 lies in the difference and misses the strip of wall 2. -/
theorem strip_one_sub {β α : ℝ} (hα : 0 < Real.sin α) (e y : ℂ)
    (h1 : (fr β y).im ∈ Ioo (min 0 (-(fr β e).im)) (max 0 (-(fr β e).im)))
    (h2 : (|(fr β e).im| + |(fr (β + α) e).im|) / Real.sin α < (fr β y).re) :
    ¬(y + e ∈ wedge β α ↔ y ∈ wedge β α) ∧ (fr (β + α) y).im < -|(fr (β + α) e).im| := by
  have e1 := second_im β α y
  simp only [wedge, mem_ofPred_eq, fr_add, Complex.add_im]
  generalize (fr β y).im = p at *
  generalize (fr (β + α) y).im = q at *
  generalize (fr β y).re = s at *
  generalize (fr β e).im = a at *
  generalize (fr (β + α) e).im = b at *
  have hpa : |p| ≤ |a| := by
    have := abs_sub_left_of_mem_uIcc (show p ∈ uIcc 0 (-a) from ⟨h1.1.le, h1.2.le⟩)
    simpa using this
  have hcp : |Real.cos α * p| ≤ |a| := by
    rw [abs_mul]; nlinarith [abs_nonneg p, Real.abs_cos_le_one α, abs_nonneg (Real.cos α)]
  rw [div_lt_iff₀ hα] at h2
  have hq : q < -|b| := by linarith [(abs_le.mp hcp).2]
  refine ⟨?_, hq⟩
  have hq0 : q < 0 := by linarith [abs_nonneg b]
  have hqb : q + b < 0 := by linarith [le_abs_self b]
  rcases le_total 0 a with ha | ha
  · rw [min_eq_right (by linarith), max_eq_left (by linarith)] at h1
    intro hiff
    exact absurd (hiff.mp ⟨by linarith [h1.1], hqb⟩).1 (not_lt.mpr h1.2.le)
  · rw [min_eq_left (by linarith), max_eq_right (by linarith)] at h1
    intro hiff
    linarith [(hiff.mpr ⟨h1.1, hq0⟩).1, h1.2]

theorem strip_two_sub {β α : ℝ} (hα : 0 < Real.sin α) (e y : ℂ)
    (h1 : (fr (β + α) y).im
      ∈ Ioo (min 0 (-(fr (β + α) e).im)) (max 0 (-(fr (β + α) e).im)))
    (h2 : (|(fr β e).im| + |(fr (β + α) e).im|) / Real.sin α < (fr (β + α) y).re) :
    ¬(y + e ∈ wedge β α ↔ y ∈ wedge β α) := by
  have e1 := first_im β α y
  simp only [wedge, mem_ofPred_eq, fr_add, Complex.add_im]
  generalize (fr β y).im = p at *
  generalize (fr (β + α) y).im = q at *
  generalize (fr (β + α) y).re = t at *
  generalize (fr β e).im = a at *
  generalize (fr (β + α) e).im = b at *
  have hqb : |q| ≤ |b| := by
    have := abs_sub_left_of_mem_uIcc (show q ∈ uIcc 0 (-b) from ⟨h1.1.le, h1.2.le⟩)
    simpa using this
  have hcq : |Real.cos α * q| ≤ |b| := by
    rw [abs_mul]; nlinarith [abs_nonneg q, Real.abs_cos_le_one α, abs_nonneg (Real.cos α)]
  rw [div_lt_iff₀ hα] at h2
  have hp : |a| < p := by linarith [(abs_le.mp hcq).1]
  have hp0 : 0 < p := by linarith [abs_nonneg a]
  have hpa : 0 < p + a := by linarith [neg_abs_le a]
  rcases le_total 0 b with hb | hb
  · rw [min_eq_right (by linarith), max_eq_left (by linarith)] at h1
    intro hiff
    linarith [(hiff.mpr ⟨hp0, h1.2⟩).2, h1.1]
  · rw [min_eq_left (by linarith), max_eq_right (by linarith)] at h1
    intro hiff
    exact absurd (hiff.mp ⟨hpa, by linarith [h1.2]⟩).2 (not_lt.mpr h1.1.le)

/-- What the estimates below need from the geometry of the two walls; σ = sin α at a corner
(corner_of_sin), σ = 1 at a straight wall (corner_pi). -/
structure Corner (β α σ : ℝ) : Prop where
  pos : 0 < σ
  cover : ∀ e y : ℂ, ¬(y + e ∈ wedge β α ↔ y ∈ wedge β α) →
    ((fr β y).im ∈ uIcc 0 (-(fr β e).im)
        ∧ -((|(fr β e).im| + |(fr (β + α) e).im|) / σ) < (fr β y).re) ∨
      ((fr (β + α) y).im ∈ uIcc 0 (-(fr (β + α) e).im)
        ∧ -((|(fr β e).im| + |(fr (β + α) e).im|) / σ) < (fr (β + α) y).re)
  one : ∀ e y : ℂ, (fr β y).im ∈ Ioo (min 0 (-(fr β e).im)) (max 0 (-(fr β e).im)) →
    (|(fr β e).im| + |(fr (β + α) e).im|) / σ < (fr β y).re →
    ¬(y + e ∈ wedge β α ↔ y ∈ wedge β α) ∧
      ¬((fr (β + α) y).im ∈ Ioo (min 0 (-(fr (β + α) e).im)) (max 0 (-(fr (β + α) e).im))
        ∧ (|(fr β e).im| + |(fr (β + α) e).im|) / σ < (fr (β + α) y).re)
  two : ∀ e y : ℂ,
    (fr (β + α) y).im ∈ Ioo (min 0 (-(fr (β + α) e).im)) (max 0 (-(fr (β + α) e).im)) →
    (|(fr β e).im| + |(fr (β + α) e).im|) / σ < (fr (β + α) y).re →
    ¬(y + e ∈ wedge β α ↔ y ∈ wedge β α)

theorem corner_of_sin {β α : ℝ} (hα : 0 < Real.sin α) : Corner β α (Real.sin α) where
  pos := hα
  cover := diffSet_cover hα
  one e y h1 h2 := by
    obtain ⟨hd, hq⟩ := strip_one_sub hα e y h1 h2
    refine ⟨hd, fun hh => ?_⟩
    have h3 : |(fr (β + α) y).im| ≤ |(fr (β + α) e).im| := by
      have := abs_sub_left_of_mem_uIcc
        (show (fr (β + α) y).im ∈ uIcc 0 (-(fr (β + α) e).im) from ⟨hh.1.1.le, hh.1.2.le⟩)
      simpa using this
    linarith [neg_abs_le (fr (β + α) y).im]
  two := strip_two_sub hα

theorem fr_pi_im (β : ℝ) (y : ℂ) : (fr (β + Real.pi) y).im = -(fr β y).im := by
  rw [second_im, Real.cos_pi, Real.sin_pi]; ring

theorem fr_pi_re (β : ℝ) (y : ℂ) : (fr (β + Real.pi) y).re = -(fr β y).re := by
  rw [second_re, Real.cos_pi, Real.sin_pi]; ring

/-- At α = π the wedge is the half-plane on one side of a straight wall. -/
theorem wedge_pi (β : ℝ) : wedge β Real.pi = {y | 0 < (fr β y).im} := by
  ext y
  simp only [wedge, mem_ofPred_eq, fr_pi_im]
  exact ⟨fun h => h.1, fun h => ⟨h, by linarith⟩⟩

theorem not_same_side {p a : ℝ} (h : (0 < p + a ∧ p ≤ 0) ∨ (p + a ≤ 0 ∧ 0 < p)) :
    ¬(0 < p + a ↔ 0 < p) := by
  rintro hiff
  rcases h with ⟨h1, h2⟩ | ⟨h1, h2⟩
  · linarith [hiff.mp h1]
  · linarith [hiff.mpr h2]

/-- The straight wall. -/
theorem corner_pi (β : ℝ) : Corner β Real.pi 1 where
  pos := one_pos
  cover e y hy := by
    simp only [wedge_pi, mem_ofPred_eq, fr_add, Complex.add_im] at hy
    simp only [fr_pi_im, fr_pi_re, abs_neg, div_one]
    generalize (fr β y).im = p at hy ⊢
    generalize (fr β y).re = s at hy ⊢
    generalize (fr β e).im = a at hy ⊢
    have ha : a ≠ 0 := by
      intro h0
      subst h0
      exact hy (by simp)
    have hpos : 0 < |a| := abs_pos.mpr ha
    have hm : (0 ≤ p ∧ p ≤ -a) ∨ (-a ≤ p ∧ p ≤ 0) := by
      by_cases hp : 0 < p
      · left
        have : ¬0 < p + a := fun h => hy ⟨fun _ => hp, fun _ => h⟩
        exact ⟨hp.le, by linarith [not_lt.mp this]⟩
      · right
        have : 0 < p + a := by
          by_contra h
          exact hy ⟨fun h' => absurd h' h, fun h' => absurd h' hp⟩
        exact ⟨by linarith, not_lt.mp hp⟩
    rcases le_total 0 s with hs | hs
    · exact Or.inl ⟨mem_uIcc.mpr hm, by linarith⟩
    · refine Or.inr ⟨mem_uIcc.mpr ?_, by linarith⟩
      rcases hm with h | h
      · exact Or.inr ⟨by linarith [h.2], by linarith [h.1]⟩
      · exact Or.inl ⟨by linarith [h.2], by linarith [h.1]⟩
  one e y h1 h2 := by
    simp only [wedge_pi, mem_ofPred_eq, fr_add, Complex.add_im, fr_pi_im, fr_pi_re, abs_neg,
      div_one] at h1 h2 ⊢
    refine ⟨not_same_side ?_, fun hh => by linarith [hh.2, abs_nonneg (fr β e).im]⟩
    generalize (fr β y).im = p at h1 ⊢
    generalize (fr β e).im = a at h1 ⊢
    rcases le_total 0 a with ha | ha
    · rw [min_eq_right (by linarith), max_eq_left (by linarith)] at h1
      exact Or.inl ⟨by linarith [h1.1], h1.2.le⟩
    · rw [min_eq_left (by linarith), max_eq_right (by linarith)] at h1
      exact Or.inr ⟨by linarith [h1.2], h1.1⟩
  two e y h1 _ := by
    simp only [wedge_pi, mem_ofPred_eq, fr_add, Complex.add_im, fr_pi_im, neg_neg] at h1 ⊢
    refine not_same_side ?_
    generalize (fr β y).im = p at h1 ⊢
    generalize (fr β e).im = a at h1 ⊢
    rcases le_total 0 a with ha | ha
    · rw [min_eq_left ha, max_eq_right ha] at h1
      exact Or.inl ⟨by linarith [h1.2], by linarith [h1.1]⟩
    · rw [min_eq_right ha, max_eq_left ha] at h1
      exact Or.inr ⟨by linarith [h1.1], by linarith [h1.2]⟩

theorem volume_uIcc' (a : ℝ) : volume (uIcc 0 (-a)) = ENNReal.ofReal |a| := by
  rw [uIcc, Real.volume_Icc]
  change ENNReal.ofReal (max 0 (-a) - min 0 (-a)) = _
  rw [max_sub_min_eq_abs, sub_zero, abs_neg]

theorem volume_Ioo' (a : ℝ) : volume (Ioo (min 0 (-a)) (max 0 (-a))) = ENNReal.ofReal |a| := by
  rw [Real.volume_Ioo, max_sub_min_eq_abs, sub_zero, abs_neg]

theorem diff_lintegral_le {f : ℝ → ℝ} {R M L β α σ : ℝ} (h : Weight f R M L) (hR : 0 < R)
    (hL : 0 ≤ L) (hα : Corner β α σ) (e : ℂ) :
    ∫⁻ y, (diffSet R β α e).indicator (fun y => ENNReal.ofReal (f ‖y‖)) y
      ≤ ENNReal.ofReal ((|(fr β e).im| + |(fr (β + α) e).im|) * (∫ r in (0 : ℝ)..R, f r)
        + (M / σ + L * R) * (|(fr β e).im| + |(fr (β + α) e).im|) ^ 2) := by
  have hM := h.M_nonneg hR
  have hσ := hα.pos
  have hF : 0 ≤ ∫ r in (0 : ℝ)..R, f r :=
    intervalIntegral.integral_nonneg hR.le fun r hr => h.nonneg r hr.1 hr.2
  obtain ⟨δ, hδ⟩ : ∃ δ, δ = (|(fr β e).im| + |(fr (β + α) e).im|) / σ := ⟨_, rfl⟩
  have hδ0 : 0 ≤ δ := by rw [hδ]; positivity
  have hpt : ∀ y, (diffSet R β α e).indicator (fun y => ENNReal.ofReal (f ‖y‖)) y
      ≤ ker f R (uIcc 0 (-(fr β e).im)) (-δ) ((fr β y).re, (fr β y).im)
        + ker f R (uIcc 0 (-(fr (β + α) e).im)) (-δ)
          ((fr (β + α) y).re, (fr (β + α) y).im) := by
    intro y
    by_cases hy : y ∈ diffSet R β α e
    · rw [indicator_of_mem hy]
      rcases hα.cover e y hy.2 with ⟨h1, h2⟩ | ⟨h1, h2⟩
      · rw [← hδ] at h2
        rw [ker_fr f R _ _ β y h1 h2 hy.1]
        exact le_add_right le_rfl
      · rw [← hδ] at h2
        rw [ker_fr f R _ _ (β + α) y h1 h2 hy.1]
        exact le_add_left le_rfl
    · rw [indicator_of_notMem hy]; exact zero_le
  have m1 := measurable_ker h.meas R (measurableSet_uIcc (a := (0 : ℝ)) (b := -(fr β e).im)) (-δ)
  have m2 := measurable_ker h.meas R
    (measurableSet_uIcc (a := (0 : ℝ)) (b := -(fr (β + α) e).im)) (-δ)
  have habs : ∀ a u : ℝ, u ∈ uIcc 0 (-a) → |u| ≤ |a| := fun a u hu => by
    simpa using abs_sub_left_of_mem_uIcc hu
  have s1 := strip_upper h hR hL (abs_nonneg (fr β e).im) hδ0 measurableSet_uIcc
    (habs _) (volume_uIcc' (fr β e).im)
  have s2 := strip_upper h hR hL (abs_nonneg (fr (β + α) e).im) hδ0 measurableSet_uIcc
    (habs _) (volume_uIcc' (fr (β + α) e).im)
  have hmeas1 : Measurable fun y : ℂ =>
      ker f R (uIcc 0 (-(fr β e).im)) (-δ) ((fr β y).re, (fr β y).im) :=
    m1.comp ((Complex.measurable_re.comp (measurable_fr β)).prodMk
      (Complex.measurable_im.comp (measurable_fr β)))
  refine (lintegral_mono hpt).trans ?_
  rw [lintegral_add_left hmeas1, lintegral_frame β m1, lintegral_frame (β + α) m2]
  refine (add_le_add s1 s2).trans ?_
  generalize |(fr β e).im| = a, |(fr (β + α) e).im| = b, (∫ r in (0 : ℝ)..R, f r) = F,
    abs_nonneg (fr β e).im = ha, abs_nonneg (fr (β + α) e).im = hb at *
  rw [← ENNReal.ofReal_add (by positivity) (by positivity)]
  refine ENNReal.ofReal_le_ofReal ?_
  have hMd : M * δ = M / σ * (a + b) := by rw [hδ]; ring
  rw [hMd]
  nlinarith [mul_nonneg (mul_nonneg hL hR.le) (mul_nonneg ha hb)]

theorem le_diff_lintegral {f : ℝ → ℝ} {R M L β α σ : ℝ} (h : Weight f R M L) (hR : 0 < R)
    (hL : 0 ≤ L) (hlow : ∀ s r, 0 ≤ s → s ≤ r → r ≤ R → f s ≤ f r + L * (r - s))
    (hα : Corner β α σ) (e : ℂ) :
    ENNReal.ofReal ((|(fr β e).im| + |(fr (β + α) e).im|) * (∫ r in (0 : ℝ)..R, f r)
        - (M / σ + L * R + M) * (|(fr β e).im| + |(fr (β + α) e).im|) ^ 2)
      ≤ ∫⁻ y, (diffSet R β α e).indicator (fun y => ENNReal.ofReal (f ‖y‖)) y := by
  have hM := h.M_nonneg hR
  have hσ := hα.pos
  obtain ⟨δ, hδ⟩ : ∃ δ, δ = (|(fr β e).im| + |(fr (β + α) e).im|) / σ := ⟨_, rfl⟩
  have hδ0 : 0 ≤ δ := by rw [hδ]; positivity
  obtain ⟨J, hJ⟩ : ∃ J : ℝ → Set ℝ, J = fun a => Ioo (min 0 (-a)) (max 0 (-a)) := ⟨_, rfl⟩
  have hJm : ∀ a, MeasurableSet (J a) := fun a => by rw [hJ]; exact measurableSet_Ioo
  have hJv : ∀ a, volume (J a) = ENNReal.ofReal |a| := fun a => by rw [hJ]; exact volume_Ioo' a
  have habs : ∀ a, ∀ u ∈ J a, |u| < |a| := fun a u hu => by
    rw [hJ] at hu
    rcases le_total 0 a with ha | ha
    · simp only [min_eq_right (neg_nonpos.mpr ha), max_eq_left (neg_nonpos.mpr ha), mem_Ioo] at hu
      rw [abs_of_neg hu.2, abs_of_nonneg ha]; linarith [hu.1]
    · simp only [min_eq_left (neg_nonneg.mpr ha), max_eq_right (neg_nonneg.mpr ha), mem_Ioo] at hu
      rw [abs_of_pos hu.1, abs_of_nonpos ha]; exact hu.2
  have hker : ∀ (γ : ℝ) (y : ℂ), ker f R (J (fr γ e).im) δ ((fr γ y).re, (fr γ y).im) ≠ 0 →
      (fr γ y).im ∈ J (fr γ e).im ∧ δ < (fr γ y).re ∧ ‖y‖ < R := by
    intro γ y hne
    have hm := mem_of_indicator_ne_zero hne
    exact ⟨hm.1, hm.2.1, by simpa only [sqrt_fr] using hm.2.2⟩
  have hpt : ∀ y, ker f R (J (fr β e).im) δ ((fr β y).re, (fr β y).im)
        + ker f R (J (fr (β + α) e).im) δ ((fr (β + α) y).re, (fr (β + α) y).im)
      ≤ (diffSet R β α e).indicator (fun y => ENNReal.ofReal (f ‖y‖)) y := by
    intro y
    by_cases k1 : ker f R (J (fr β e).im) δ ((fr β y).re, (fr β y).im) = 0
    · by_cases k2 : ker f R (J (fr (β + α) e).im) δ ((fr (β + α) y).re, (fr (β + α) y).im) = 0
      · rw [k1, k2, add_zero]; exact zero_le
      · obtain ⟨a1, a2, a3⟩ := hker _ _ k2
        have hd := hα.two e y (by rw [hJ] at a1; exact a1) (by rw [← hδ]; exact a2)
        rw [k1, zero_add, ker_fr f R _ _ _ y a1 a2 a3,
          indicator_of_mem (show y ∈ diffSet R β α e from ⟨a3, hd⟩)]
    · obtain ⟨a1, a2, a3⟩ := hker _ _ k1
      obtain ⟨hd, hq⟩ := hα.one e y (by rw [hJ] at a1; exact a1)
        (by rw [← hδ]; exact a2)
      have k2 : ker f R (J (fr (β + α) e).im) δ ((fr (β + α) y).re, (fr (β + α) y).im) = 0 := by
        by_contra k2
        obtain ⟨c1, c2, _⟩ := hker _ _ k2
        exact hq ⟨by rw [hJ] at c1; exact c1, by rw [← hδ]; exact c2⟩
      rw [k2, add_zero, ker_fr f R _ _ _ y a1 a2 a3,
        indicator_of_mem (show y ∈ diffSet R β α e from ⟨a3, hd⟩)]
  have m1 := measurable_ker h.meas R (hJm (fr β e).im) δ
  have m2 := measurable_ker h.meas R (hJm (fr (β + α) e).im) δ
  have s1 := strip_lower h hR hL hlow (abs_nonneg (fr β e).im) hδ0 (hJm _) (habs _) (hJv _)
  have s2 := strip_lower h hR hL hlow (abs_nonneg (fr (β + α) e).im) hδ0 (hJm _) (habs _) (hJv _)
  have hmeas1 : Measurable fun y : ℂ =>
      ker f R (J (fr β e).im) δ ((fr β y).re, (fr β y).im) :=
    m1.comp ((Complex.measurable_re.comp (measurable_fr β)).prodMk
      (Complex.measurable_im.comp (measurable_fr β)))
  refine le_trans ?_ (lintegral_mono hpt)
  rw [lintegral_add_left hmeas1, lintegral_frame β m1, lintegral_frame (β + α) m2]
  refine le_trans ?_ (add_le_add s1 s2)
  refine le_trans (ENNReal.ofReal_le_ofReal ?_) ENNReal.ofReal_add_le
  have ha := abs_nonneg (fr β e).im
  have hb := abs_nonneg (fr (β + α) e).im
  generalize |(fr β e).im| = a at *
  generalize |(fr (β + α) e).im| = b at *
  have hMd : M * δ = M / σ * (a + b) := by rw [hδ]; ring
  rw [hMd]
  nlinarith [mul_nonneg (mul_nonneg hL hR.le) (mul_nonneg ha hb), mul_nonneg hM (mul_nonneg ha hb)]

/-! ## D. L¹ distance of the two scenes and mass of the corner -/

/-- Scene around the corner: convex (the wedge) or reflex (its complement). -/
def IsCorner (A : Set ℂ) (β α : ℝ) : Prop := A = wedge β α ∨ A = (wedge β α)ᶜ

theorem IsCorner.measurableSet {A : Set ℂ} {β α : ℝ} (hA : IsCorner A β α) : MeasurableSet A := by
  rcases hA with rfl | rfl
  · exact measurableSet_wedge β α
  · exact (measurableSet_wedge β α).compl

/-- Shape density seen from the point displaced by e. -/
def dens (f : ℝ → ℝ) (A : Set ℂ) (e y : ℂ) : ℝ := f ‖y‖ * A.indicator (fun _ => (1 : ℝ)) (y + e)

theorem dens_integrableOn {f : ℝ → ℝ} {R M L : ℝ} (h : Weight f R M L) {A : Set ℂ}
    (hA : MeasurableSet A) (e : ℂ) : IntegrableOn (dens f A e) (Metric.ball 0 R) volume := by
  have hm : Measurable (dens f A e) :=
    (h.meas.comp measurable_norm).mul
      ((measurable_const.indicator hA).comp (measurable_id.add_const e))
  refine Measure.integrableOn_of_bounded (M := M) measure_ball_lt_top.ne hm.aestronglyMeasurable ?_
  refine ae_restrict_of_forall_mem measurableSet_ball fun y hy => ?_
  have hy' : ‖y‖ < R := by simpa using hy
  have h0 := h.nonneg _ (norm_nonneg y) hy'.le
  have h1 := h.le _ (norm_nonneg y) hy'.le
  unfold dens
  by_cases hm : y + e ∈ A
  · rw [indicator_of_mem hm, mul_one, Real.norm_eq_abs, abs_of_nonneg h0]; exact h1
  · rw [indicator_of_notMem hm, mul_zero, norm_zero]; exact h0.trans h1

theorem ofReal_L1 {f : ℝ → ℝ} {R M L β α : ℝ} (h : Weight f R M L) {A : Set ℂ}
    (hA : IsCorner A β α) (e : ℂ) :
    ENNReal.ofReal (∫ y in Metric.ball 0 R, |dens f A e y - dens f A 0 y|)
      = ∫⁻ y, (diffSet R β α e).indicator (fun y => ENNReal.ofReal (f ‖y‖)) y := by
  have hi : IntegrableOn (fun y => |dens f A e y - dens f A 0 y|) (Metric.ball 0 R) volume :=
    ((dens_integrableOn h hA.measurableSet e).sub (dens_integrableOn h hA.measurableSet 0)).abs
  rw [ofReal_integral_eq_lintegral_ofReal hi (Filter.Eventually.of_forall fun y => abs_nonneg _),
    ← lintegral_indicator measurableSet_ball]
  refine lintegral_congr fun y => ?_
  by_cases hy : ‖y‖ < R
  · rw [indicator_of_mem (show y ∈ Metric.ball (0 : ℂ) R by simpa using hy)]
    have h0 := h.nonneg _ (norm_nonneg y) hy.le
    by_cases h1 : y + e ∈ wedge β α <;> by_cases h2 : y ∈ wedge β α <;>
      rcases hA with rfl | rfl <;>
      simp [dens, diffSet, hy, h1, h2, abs_of_nonneg h0]
  · rw [indicator_of_notMem (show y ∉ Metric.ball (0 : ℂ) R by simpa using hy),
      indicator_of_notMem (show y ∉ diffSet R β α e from fun hh => hy hh.1)]

theorem L1_upper {f : ℝ → ℝ} {R M L β α σ : ℝ} (h : Weight f R M L) (hR : 0 < R) (hL : 0 ≤ L)
    (hα : Corner β α σ) {A : Set ℂ} (hA : IsCorner A β α) (e : ℂ) :
    ∫ y in Metric.ball 0 R, |dens f A e y - dens f A 0 y|
      ≤ (|(fr β e).im| + |(fr (β + α) e).im|) * (∫ r in (0 : ℝ)..R, f r)
        + (M / σ + L * R) * (|(fr β e).im| + |(fr (β + α) e).im|) ^ 2 := by
  have hM := h.M_nonneg hR
  have hσ := hα.pos
  have hF : 0 ≤ ∫ r in (0 : ℝ)..R, f r :=
    intervalIntegral.integral_nonneg hR.le fun r hr => h.nonneg r hr.1 hr.2
  refine (ENNReal.ofReal_le_ofReal_iff (by positivity)).mp ?_
  rw [ofReal_L1 h hA]
  exact diff_lintegral_le h hR hL hα e

theorem L1_lower {f : ℝ → ℝ} {R M L β α σ : ℝ} (h : Weight f R M L) (hR : 0 < R) (hL : 0 ≤ L)
    (hlow : ∀ s r, 0 ≤ s → s ≤ r → r ≤ R → f s ≤ f r + L * (r - s))
    (hα : Corner β α σ) {A : Set ℂ} (hA : IsCorner A β α) (e : ℂ) :
    (|(fr β e).im| + |(fr (β + α) e).im|) * (∫ r in (0 : ℝ)..R, f r)
        - (M / σ + L * R + M) * (|(fr β e).im| + |(fr (β + α) e).im|) ^ 2
      ≤ ∫ y in Metric.ball 0 R, |dens f A e y - dens f A 0 y| := by
  refine (ENNReal.ofReal_le_ofReal_iff (integral_nonneg fun y => abs_nonneg _)).mp ?_
  rw [ofReal_L1 h hA]
  exact le_diff_lintegral h hR hL hlow hα e

/-- Polar integration of a radial weight over a sector of angles (0, α) or the whole disc. -/
theorem polar_mass (f : ℝ → ℝ) {R : ℝ} (hR : 0 < R) (S : Set ℂ) (T : Set ℝ)
    (hT : MeasurableSet T) (hTs : T ⊆ Ioo (-Real.pi) Real.pi)
    (hS : ∀ r, 0 < r → r < R → ∀ θ ∈ Ioo (-Real.pi) Real.pi,
      (Complex.polarCoord.symm (r, θ) ∈ S ↔ θ ∈ T)) :
    ∫ y in Metric.ball 0 R, f ‖y‖ * S.indicator (fun _ => (1 : ℝ)) y
      = volume.real T * ∫ r in (0 : ℝ)..R, f r * r := by
  have hn : ∀ p : ℝ × ℝ, 0 < p.1 → ‖Complex.polarCoord.symm p‖ = p.1 := fun p hp => by
    rw [Complex.norm_polarCoord_symm, abs_of_pos hp]
  have key : ∀ p ∈ polarCoord.target,
      p.1 • (Metric.ball (0 : ℂ) R).indicator
        (fun y => f ‖y‖ * S.indicator (fun _ => (1 : ℝ)) y) (Complex.polarCoord.symm p)
      = (Ioo 0 R ×ˢ T).indicator (fun p : ℝ × ℝ => (f p.1 * p.1) * (1 : ℝ)) p := by
    rintro ⟨r, θ⟩ hp
    simp only [polarCoord_target, mem_prod, mem_Ioi] at hp
    have hnr := hn (r, θ) hp.1
    by_cases hr : r < R
    · have hb : Complex.polarCoord.symm (r, θ) ∈ Metric.ball (0 : ℂ) R := by
        rw [mem_ball_zero_iff, hnr]; exact hr
      rw [indicator_of_mem hb, hnr]
      by_cases hθ : θ ∈ T
      · rw [indicator_of_mem ((hS r hp.1 hr θ hp.2).mpr hθ),
          indicator_of_mem (show (r, θ) ∈ Ioo 0 R ×ˢ T from ⟨⟨hp.1, hr⟩, hθ⟩), smul_eq_mul]
        ring
      · rw [indicator_of_notMem fun hh => hθ ((hS r hp.1 hr θ hp.2).mp hh),
          indicator_of_notMem (show (r, θ) ∉ Ioo 0 R ×ˢ T from fun hh => hθ hh.2)]
        simp
    · have hb : Complex.polarCoord.symm (r, θ) ∉ Metric.ball (0 : ℂ) R := by
        rw [mem_ball_zero_iff, hnr]; exact hr
      rw [indicator_of_notMem hb,
        indicator_of_notMem (show (r, θ) ∉ Ioo 0 R ×ˢ T from fun hh => hr hh.1.2), smul_zero]
  have hsub : Ioo 0 R ×ˢ T ⊆ polarCoord.target := by
    rw [polarCoord_target]; exact prod_mono Ioo_subset_Ioi_self hTs
  rw [← integral_indicator measurableSet_ball, ← Complex.integral_comp_polarCoord_symm,
    setIntegral_congr_fun polarCoord.open_target.measurableSet key,
    setIntegral_indicator (measurableSet_Ioo.prod hT), inter_eq_right.mpr hsub,
    Measure.volume_eq_prod, setIntegral_prod_mul (fun r => f r * r) (fun _ => (1 : ℝ)),
    intervalIntegral.integral_of_le hR.le, integral_Ioc_eq_integral_Ioo, setIntegral_const,
    smul_eq_mul, mul_one, mul_comm]

/-- ‖W(x)‖₁ at a convex corner of opening α is α F2. -/
theorem mass_wedge (f : ℝ → ℝ) {R β α : ℝ} (hR : 0 < R) (h0 : 0 < α) (hπ : α ≤ Real.pi) :
    ∫ y in Metric.ball 0 R, dens f (wedge β α) 0 y = α * ∫ r in (0 : ℝ)..R, f r * r := by
  have hmeas : MeasurableEmbedding (fr β) :=
    (rotation (Circle.exp (-β))).toHomeomorph.measurableEmbedding
  obtain ⟨S, hS⟩ : ∃ S : Set ℂ,
      S = {p : ℂ | 0 < p.im ∧ Real.cos α * p.im - Real.sin α * p.re < 0} := ⟨_, rfl⟩
  have e1 : ∫ y in Metric.ball 0 R, dens f (wedge β α) 0 y
      = ∫ p in Metric.ball 0 R, f ‖p‖ * S.indicator (fun _ => (1 : ℝ)) p := by
    have e2 := (mp_fr β).setIntegral_preimage_emb hmeas
      (fun p => f ‖p‖ * S.indicator (fun _ => (1 : ℝ)) p) (Metric.ball 0 R)
    have e3 : fr β ⁻¹' Metric.ball 0 R = Metric.ball 0 R := by
      ext y; simp [norm_fr]
    rw [← e2, e3]
    refine setIntegral_congr_fun measurableSet_ball fun y _ => ?_
    have hiff : fr β y ∈ S ↔ y + 0 ∈ wedge β α := by
      rw [hS, add_zero]
      simp only [wedge, mem_ofPred_eq, second_im]
    simp only [dens, norm_fr]
    by_cases hy : y + 0 ∈ wedge β α
    · rw [indicator_of_mem hy, indicator_of_mem (hiff.mpr hy)]
    · rw [indicator_of_notMem hy, indicator_of_notMem fun hh => hy (hiff.mp hh)]
  rw [e1, polar_mass f hR S (Ioo 0 α) measurableSet_Ioo
    (Ioo_subset_Ioo (by linarith [Real.pi_pos]) hπ) ?_]
  · rw [Real.volume_real_Ioo_of_le h0.le, sub_zero]
  · intro r hr _ θ hθ
    have hre : (Complex.polarCoord.symm (r, θ)).re = r * Real.cos θ := by
      rw [Complex.polarCoord_symm_apply]; simp [Complex.cos_ofReal_re, Complex.sin_ofReal_im]
    have him : (Complex.polarCoord.symm (r, θ)).im = r * Real.sin θ := by
      rw [Complex.polarCoord_symm_apply]; simp [Complex.cos_ofReal_im, Complex.sin_ofReal_re]
    have hsub : Real.cos α * (r * Real.sin θ) - Real.sin α * (r * Real.cos θ)
        = r * Real.sin (θ - α) := by rw [Real.sin_sub]; ring
    rw [hS, mem_ofPred_eq, hre, him, hsub]
    constructor
    · rintro ⟨h1, h2⟩
      have hs : 0 < Real.sin θ := pos_of_mul_pos_right h1 hr.le
      have hθ0 : 0 < θ := by
        by_contra hcon
        exact absurd hs (not_lt.mpr
          (Real.sin_nonpos_of_nonpos_of_neg_pi_le (not_lt.mp hcon) hθ.1.le))
      refine ⟨hθ0, ?_⟩
      by_contra hcon
      have : 0 ≤ Real.sin (θ - α) :=
        Real.sin_nonneg_of_nonneg_of_le_pi (by linarith [not_lt.mp hcon]) (by linarith [hθ.2])
      nlinarith
    · rintro ⟨h1, h2⟩
      exact ⟨mul_pos hr (Real.sin_pos_of_pos_of_lt_pi h1 hθ.2),
        mul_neg_of_pos_of_neg hr
          (Real.sin_neg_of_neg_of_neg_pi_lt (by linarith) (by linarith))⟩

/-- ‖W(x)‖₁ at a reflex corner of opening 2π - α is (2π - α) F2. -/
theorem mass_reflex {f : ℝ → ℝ} {R M L β α : ℝ} (h : Weight f R M L) (hR : 0 < R) (h0 : 0 < α)
    (hπ : α < Real.pi) :
    ∫ y in Metric.ball 0 R, dens f (wedge β α)ᶜ 0 y
      = (2 * Real.pi - α) * ∫ r in (0 : ℝ)..R, f r * r := by
  have hall := polar_mass f hR univ (Ioo (-Real.pi) Real.pi) measurableSet_Ioo le_rfl
    (fun r _ _ θ hθ => ⟨fun _ => hθ, fun _ => mem_univ _⟩)
  rw [Real.volume_real_Ioo_of_le (by linarith [Real.pi_pos])] at hall
  have hw := mass_wedge f (β := β) hR h0 hπ.le
  have hi := dens_integrableOn h (measurableSet_wedge β α) 0
  have hi' := dens_integrableOn h (measurableSet_wedge β α).compl 0
  have hsum := integral_add hi' hi
  have e1 : ∫ y in Metric.ball 0 R, (dens f (wedge β α)ᶜ 0 y + dens f (wedge β α) 0 y)
      = ∫ y in Metric.ball 0 R, f ‖y‖ * (univ : Set ℂ).indicator (fun _ => (1 : ℝ)) y := by
    refine setIntegral_congr_fun measurableSet_ball fun y _ => ?_
    by_cases hy : y ∈ wedge β α <;> simp [dens, hy]
  rw [e1, hall, hw] at hsum
  linarith

/-! ## E. Grids -/

/-- One component of W at the point x: weighted area of the house Ω in the cell c moved to x. -/
def Wcell (f : ℝ → ℝ) (Ω c : Set ℂ) (x : ℂ) : ℝ :=
  ∫ y in c, f ‖y‖ * Ω.indicator (fun _ => (1 : ℝ)) (x + y)

/-- A finite measurable partition of the disc of radius R. -/
structure Grid (R : ℝ) (K : ℕ) (c : ℕ → Set ℂ) : Prop where
  meas : ∀ i, MeasurableSet (c i)
  disj : Set.PairwiseDisjoint (↑(Finset.range K)) c
  cover : (⋃ i ∈ Finset.range K, c i) = Metric.ball 0 R

theorem Grid.sub {R : ℝ} {K : ℕ} {c : ℕ → Set ℂ} (hc : Grid R K c) {i : ℕ}
    (hi : i ∈ Finset.range K) : c i ⊆ Metric.ball 0 R := by
  rw [← hc.cover]; exact Set.subset_iUnion₂ (s := fun i _ => c i) i hi

theorem Grid.sum {R : ℝ} {K : ℕ} {c : ℕ → Set ℂ} (hc : Grid R K c) {g : ℂ → ℝ}
    (hg : IntegrableOn g (Metric.ball 0 R) volume) :
    ∑ i ∈ Finset.range K, ∫ y in c i, g y = ∫ y in Metric.ball 0 R, g y := by
  rw [← hc.cover]
  exact (integral_biUnion_finset (Finset.range K) (fun i _ => hc.meas i) hc.disj
    (fun i hi => hg.mono_set (hc.sub hi))).symm

/-- Every grid distance is at most the L¹ distance. -/
theorem Grid.le_L1 {R : ℝ} {K : ℕ} {c : ℕ → Set ℂ} (hc : Grid R K c) {g : ℂ → ℝ}
    (hg : IntegrableOn g (Metric.ball 0 R) volume) :
    ∑ i ∈ Finset.range K, |∫ y in c i, g y| ≤ ∫ y in Metric.ball 0 R, |g y| := by
  rw [← hc.sum hg.abs]
  exact Finset.sum_le_sum fun i _ => abs_integral_le_integral_abs

/-- Grids of small mesh reach the L¹ distance up to any η > 0. -/
theorem Grid.near_L1 {R : ℝ} {g : ℂ → ℝ} (hg : IntegrableOn g (Metric.ball 0 R) volume) {η : ℝ}
    (hη : 0 < η) :
    ∃ ρ > 0, ∀ (K : ℕ) (c : ℕ → Set ℂ), Grid R K c →
      (∀ i ∈ Finset.range K, ∀ x ∈ c i, ∀ y ∈ c i, dist x y < ρ) →
      (∫ y in Metric.ball 0 R, |g y|) - η ≤ ∑ i ∈ Finset.range K, |∫ y in c i, g y| := by
  have hH : Integrable ((Metric.ball (0 : ℂ) R).indicator g) volume :=
    hg.integrable_indicator measurableSet_ball
  obtain ⟨φ, hφs, hφle, hφc, hφi⟩ :=
    hH.exists_hasCompactSupport_integral_sub_le (ε := η / 4) (by linarith)
  have hφU : ∫ y in Metric.ball 0 R, |g y - φ y| ≤ η / 4 := by
    have e : ∫ y in Metric.ball 0 R, |g y - φ y|
        = ∫ y in Metric.ball 0 R, ‖(Metric.ball (0 : ℂ) R).indicator g y - φ y‖ :=
      setIntegral_congr_fun measurableSet_ball fun y hy => by
        simp only [indicator_of_mem hy, Real.norm_eq_abs]
    rw [e]
    exact (setIntegral_le_integral (hH.sub hφi).norm
      (Filter.Eventually.of_forall fun y => norm_nonneg _)).trans hφle
  obtain ⟨m, hm⟩ : ∃ m : ℝ, m = volume.real (Metric.ball (0 : ℂ) R) := ⟨_, rfl⟩
  have hm0 : 0 ≤ m := by rw [hm]; exact measureReal_nonneg
  obtain ⟨ω, hωdef⟩ : ∃ ω : ℝ, ω = η / (4 * (m + 1)) := ⟨_, rfl⟩
  have hωpos : 0 < ω := by rw [hωdef]; positivity
  have hωm : ω * (m + 1) = η / 4 := by rw [hωdef]; field_simp
  obtain ⟨ρ, hρ, huc⟩ := Metric.uniformContinuous_iff.mp
    (hφs.uniformContinuous_of_continuous hφc) ω hωpos
  refine ⟨ρ, hρ, fun K c hc hmesh => ?_⟩
  have hfin : volume (Metric.ball (0 : ℂ) R) ≠ ∞ := measure_ball_lt_top.ne
  have hgφ : IntegrableOn (fun y => |g y - φ y|) (Metric.ball 0 R) volume :=
    (hg.sub hφi.integrableOn).abs
  have hd : IntegrableOn (fun y => |g y - φ y| + ω) (Metric.ball 0 R) volume :=
    hgφ.add (integrableOn_const hfin)
  have cell : ∀ i ∈ Finset.range K,
      ∫ y in c i, |g y| ≤ |∫ y in c i, g y| + 2 * ∫ y in c i, (|g y - φ y| + ω) := by
    intro i hi
    have hgi := hg.mono_set (hc.sub hi)
    have hdi := hd.mono_set (hc.sub hi)
    have hfi : volume (c i) ≠ ∞ := measure_ne_top_of_subset (hc.sub hi) hfin
    rcases (c i).eq_empty_or_nonempty with hemp | ⟨p, hp⟩
    · simp [hemp]
    have hk : IntegrableOn (fun _ : ℂ => φ p) (c i) volume := integrableOn_const hfi
    have hgk : IntegrableOn (fun y => |g y - φ p|) (c i) volume := (hgi.sub hk).abs
    have b1 : ∫ y in c i, |g y - φ p| ≤ ∫ y in c i, (|g y - φ y| + ω) :=
      setIntegral_mono_on hgk hdi (hc.meas i) fun y hy => by
        have t := huc (hmesh i hi y hy p hp)
        rw [Real.dist_eq] at t
        have := abs_sub_le (g y) (φ y) (φ p)
        linarith
    have b2 : ∫ y in c i, |g y| ≤ ∫ y in c i, (|g y - φ p| + |φ p|) :=
      setIntegral_mono_on hgi.abs (hgk.add hk.abs) (hc.meas i) fun y _ => by
        have := abs_add_le (g y - φ p) (φ p)
        simpa using this
    have b3 : ∫ y in c i, (|g y - φ p| + |φ p|)
        = (∫ y in c i, |g y - φ p|) + ∫ y in c i, |φ p| := integral_add hgk hk.abs
    have b4 : ∫ y in c i, |φ p| = |∫ y in c i, φ p| := by
      rw [setIntegral_const, setIntegral_const, smul_eq_mul, smul_eq_mul, abs_mul,
        abs_of_nonneg measureReal_nonneg]
    have b5 : ∫ y in c i, φ p = (∫ y in c i, g y) - ∫ y in c i, (g y - φ p) := by
      rw [integral_sub hgi hk]; ring
    have b6 : |∫ y in c i, φ p| ≤ |∫ y in c i, g y| + ∫ y in c i, |g y - φ p| := by
      rw [b5]
      exact (abs_sub _ _).trans (add_le_add le_rfl abs_integral_le_integral_abs)
    linarith
  have s1 := Finset.sum_le_sum cell
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, hc.sum hg.abs, hc.sum hd,
    integral_add hgφ (integrableOn_const hfin), setIntegral_const,
    smul_eq_mul, ← hm] at s1
  nlinarith

/-! ## F. Mệnh đề md:lech -/

section Main
variable {f : ℝ → ℝ} {R M L β α σ : ℝ} {A Ω : Set ℂ} {x e : ℂ} {K : ℕ} {c : ℕ → Set ℂ}

/-- The two walls are longer than R + |e|: up to that radius the house Ω seen from the corner x is
the corner A. -/
def WallsLonger (Ω A : Set ℂ) (x e : ℂ) (R : ℝ) : Prop :=
  ∀ y : ℂ, ‖y‖ < R + ‖e‖ → (x + y ∈ Ω ↔ y ∈ A)

theorem Wcell_offset (hc : Grid R K c) (hΩ : WallsLonger Ω A x e R) {i : ℕ}
    (hi : i ∈ Finset.range K) (d : ℂ) (hd : ‖d‖ ≤ ‖e‖) :
    Wcell f Ω (c i) (x + d) = ∫ y in c i, dens f A d y := by
  refine setIntegral_congr_fun (hc.meas i) fun y hy => ?_
  have hy' : ‖y‖ < R := by simpa using hc.sub hi hy
  have hiff := hΩ (y + d) (by linarith [norm_add_le y d])
  rw [show x + (y + d) = x + d + y by ring] at hiff
  simp only [dens]
  by_cases hm : y + d ∈ A
  · rw [indicator_of_mem hm, indicator_of_mem (hiff.mpr hm)]
  · rw [indicator_of_notMem hm, indicator_of_notMem fun hh => hm (hiff.mp hh)]

theorem Wcell_diff (h : Weight f R M L) (hc : Grid R K c) (hA : IsCorner A β α)
    (hΩ : WallsLonger Ω A x e R) {i : ℕ} (hi : i ∈ Finset.range K) :
    Wcell f Ω (c i) (x + e) - Wcell f Ω (c i) x = ∫ y in c i, (dens f A e y - dens f A 0 y) := by
  have h0 := Wcell_offset (f := f) hc hΩ hi 0 (by simp)
  rw [add_zero] at h0
  rw [Wcell_offset hc hΩ hi e le_rfl, h0]
  exact (integral_sub ((dens_integrableOn h hA.measurableSet e).mono_set (hc.sub hi))
    ((dens_integrableOn h hA.measurableSet 0).mono_set (hc.sub hi))).symm

/-- Mệnh đề md:lech, upper bound for every grid, convex or reflex corner. -/
theorem vertex_offset_upper (h : Weight f R M L) (hR : 0 < R) (hL : 0 ≤ L) (hα : Corner β α σ)
    (hA : IsCorner A β α) (hΩ : WallsLonger Ω A x e R) (hc : Grid R K c) :
    ∑ i ∈ Finset.range K, |Wcell f Ω (c i) (x + e) - Wcell f Ω (c i) x|
      ≤ (|(fr β e).im| + |(fr (β + α) e).im|) * (∫ r in (0 : ℝ)..R, f r)
        + (M / σ + L * R) * (|(fr β e).im| + |(fr (β + α) e).im|) ^ 2 := by
  rw [Finset.sum_congr rfl fun i hi => by rw [Wcell_diff h hc hA hΩ hi]]
  exact (hc.le_L1 ((dens_integrableOn h hA.measurableSet e).sub
    (dens_integrableOn h hA.measurableSet 0))).trans (L1_upper h hR hL hα hA e)

/-- ‖W(x)‖₁ is the mass of the corner, for every grid. -/
theorem norm_W (h : Weight f R M L) (hA : IsCorner A β α) (hΩ : WallsLonger Ω A x e R)
    (hc : Grid R K c) :
    ∑ i ∈ Finset.range K, |Wcell f Ω (c i) x| = ∫ y in Metric.ball 0 R, dens f A 0 y := by
  rw [← hc.sum (dens_integrableOn h hA.measurableSet 0)]
  refine Finset.sum_congr rfl fun i hi => ?_
  have h0 := Wcell_offset (f := f) hc hΩ hi 0 (by simp)
  rw [add_zero] at h0
  rw [h0]
  refine abs_of_nonneg (setIntegral_nonneg (hc.meas i) fun y hy => ?_)
  have hy' : ‖y‖ < R := by simpa using hc.sub hi hy
  exact mul_nonneg (h.nonneg _ (norm_nonneg y) hy'.le) (indicator_nonneg (fun _ _ => zero_le_one) _)

/-- Mệnh đề md:lech as stated: relative change of W at a convex corner of opening α. -/
theorem vertex_offset_ratio (h : Weight f R M L) (hR : 0 < R) (hL : 0 ≤ L) (h0 : 0 < α)
    (hπ : α < Real.pi) (hF : 0 < ∫ r in (0 : ℝ)..R, f r * r)
    (hΩ : WallsLonger Ω (wedge β α) x e R) (hc : Grid R K c) :
    (∑ i ∈ Finset.range K, |Wcell f Ω (c i) (x + e) - Wcell f Ω (c i) x|)
        / ∑ i ∈ Finset.range K, |Wcell f Ω (c i) x|
      ≤ ((|(fr β e).im| + |(fr (β + α) e).im|) * (∫ r in (0 : ℝ)..R, f r)
        + (M / Real.sin α + L * R) * (|(fr β e).im| + |(fr (β + α) e).im|) ^ 2)
          / (α * ∫ r in (0 : ℝ)..R, f r * r) := by
  rw [norm_W h (Or.inl rfl) hΩ hc, mass_wedge f hR h0 hπ.le]
  exact div_le_div_of_nonneg_right (vertex_offset_upper h hR hL
    (corner_of_sin (Real.sin_pos_of_pos_of_lt_pi h0 hπ)) (Or.inl rfl) hΩ hc) (mul_pos h0 hF).le

/-- The same at a reflex corner: the opening of the house is 2π - α. -/
theorem vertex_offset_ratio_reflex (h : Weight f R M L) (hR : 0 < R) (hL : 0 ≤ L) (h0 : 0 < α)
    (hπ : α < Real.pi) (hF : 0 < ∫ r in (0 : ℝ)..R, f r * r)
    (hΩ : WallsLonger Ω (wedge β α)ᶜ x e R) (hc : Grid R K c) :
    (∑ i ∈ Finset.range K, |Wcell f Ω (c i) (x + e) - Wcell f Ω (c i) x|)
        / ∑ i ∈ Finset.range K, |Wcell f Ω (c i) x|
      ≤ ((|(fr β e).im| + |(fr (β + α) e).im|) * (∫ r in (0 : ℝ)..R, f r)
        + (M / Real.sin α + L * R) * (|(fr β e).im| + |(fr (β + α) e).im|) ^ 2)
          / ((2 * Real.pi - α) * ∫ r in (0 : ℝ)..R, f r * r) := by
  rw [norm_W h (Or.inr rfl) hΩ hc, mass_reflex h hR h0 hπ]
  exact div_le_div_of_nonneg_right (vertex_offset_upper h hR hL
    (corner_of_sin (Real.sin_pos_of_pos_of_lt_pi h0 hπ)) (Or.inr rfl) hΩ hc)
    (mul_pos (by linarith) hF).le

/-- The straight wall, α = π: Ω is a half-plane near x and both normals are ± n. -/
theorem vertex_offset_ratio_wall (h : Weight f R M L) (hR : 0 < R) (hL : 0 ≤ L)
    (hF : 0 < ∫ r in (0 : ℝ)..R, f r * r)
    (hΩ : WallsLonger Ω {y | 0 < (fr β y).im} x e R) (hc : Grid R K c) :
    (∑ i ∈ Finset.range K, |Wcell f Ω (c i) (x + e) - Wcell f Ω (c i) x|)
        / ∑ i ∈ Finset.range K, |Wcell f Ω (c i) x|
      ≤ (2 * |(fr β e).im| * (∫ r in (0 : ℝ)..R, f r)
        + (M + L * R) * (2 * |(fr β e).im|) ^ 2) / (Real.pi * ∫ r in (0 : ℝ)..R, f r * r) := by
  rw [← wedge_pi] at hΩ
  have h1 := vertex_offset_upper h hR hL (corner_pi β) (Or.inl rfl) hΩ hc
  rw [fr_pi_im, abs_neg, div_one, ← two_mul] at h1
  rw [norm_W h (Or.inl rfl) hΩ hc, mass_wedge f hR Real.pi_pos le_rfl]
  exact div_le_div_of_nonneg_right h1 (mul_pos Real.pi_pos hF).le

/-- Mệnh đề md:lech, "equality to first order on fine grids". -/
theorem vertex_offset_attained (h : Weight f R M L) (hR : 0 < R) (hL : 0 ≤ L)
    (hlow : ∀ s r, 0 ≤ s → s ≤ r → r ≤ R → f s ≤ f r + L * (r - s))
    (hα : Corner β α σ) (hA : IsCorner A β α) (hΩ : WallsLonger Ω A x e R) {η : ℝ}
    (hη : 0 < η) :
    ∃ ρ > 0, ∀ (K : ℕ) (c : ℕ → Set ℂ), Grid R K c →
      (∀ i ∈ Finset.range K, ∀ y ∈ c i, ∀ z ∈ c i, dist y z < ρ) →
      (|(fr β e).im| + |(fr (β + α) e).im|) * (∫ r in (0 : ℝ)..R, f r)
          - (M / σ + L * R + M) * (|(fr β e).im| + |(fr (β + α) e).im|) ^ 2 - η
        ≤ ∑ i ∈ Finset.range K, |Wcell f Ω (c i) (x + e) - Wcell f Ω (c i) x| := by
  obtain ⟨ρ, hρ, hgrid⟩ := Grid.near_L1 ((dens_integrableOn h hA.measurableSet e).sub
    (dens_integrableOn h hA.measurableSet 0)) hη
  refine ⟨ρ, hρ, fun K c hc hmesh => ?_⟩
  rw [Finset.sum_congr rfl fun i hi => by rw [Wcell_diff h hc hA hΩ hi]]
  have t1 := hgrid K c hc hmesh
  have t2 := L1_lower h hR hL hlow hα hA e
  exact (sub_le_sub_right t2 η).trans t1

/-- f ≡ 1 satisfies the hypotheses with M = 1, L = 0. -/
theorem weight_one (R : ℝ) : Weight (fun _ => 1) R 1 0 :=
  ⟨measurable_const, fun _ _ _ => zero_le_one, fun _ _ _ => le_rfl, fun _ _ _ _ _ => by simp⟩

/-- f ≡ 1: the relative change is at most (2/(αR)) (w + w²/(R sin α)), w = |e·n₁| + |e·n₂|. -/
theorem vertex_offset_ratio_one (hR : 0 < R) (h0 : 0 < α) (hπ : α < Real.pi)
    (hΩ : WallsLonger Ω (wedge β α) x e R) (hc : Grid R K c) :
    (∑ i ∈ Finset.range K, |Wcell (fun _ => 1) Ω (c i) (x + e) - Wcell (fun _ => 1) Ω (c i) x|)
        / ∑ i ∈ Finset.range K, |Wcell (fun _ => 1) Ω (c i) x|
      ≤ 2 / (α * R) * ((|(fr β e).im| + |(fr (β + α) e).im|)
        + (|(fr β e).im| + |(fr (β + α) e).im|) ^ 2 / (R * Real.sin α)) := by
  have hs := Real.sin_pos_of_pos_of_lt_pi h0 hπ
  have e1 : ∫ _r in (0 : ℝ)..R, (1 : ℝ) = R := by simp
  have e2 : ∫ r in (0 : ℝ)..R, (1 : ℝ) * r = R ^ 2 / 2 := by simp [integral_id]
  have h := vertex_offset_ratio (weight_one R) hR le_rfl h0 hπ (by rw [e2]; positivity) hΩ hc
  rw [e1, e2] at h
  refine h.trans (le_of_eq ?_)
  field_simp
  ring

/-- Every nonincreasing weight with 0 ≤ f ≤ f 0 satisfies them with L = 0. -/
theorem weight_antitone {f : ℝ → ℝ} {R : ℝ} (hf : Antitone f)
    (h0 : ∀ r, 0 ≤ r → r ≤ R → 0 ≤ f r) : Weight f R (f 0) 0 :=
  ⟨hf.measurable, h0, fun _ hr _ => hf hr, fun _ _ _ hsr _ => by simpa using hf hsr⟩

end Main

/-! ## G. The ring-sector cells are a grid of small mesh -/

theorem exp_sub_exp_le (a b : ℝ) :
    ‖Complex.exp (a * Complex.I) - Complex.exp (b * Complex.I)‖ ≤ |a - b| := by
  have key : ‖Complex.exp (a * Complex.I) - Complex.exp (b * Complex.I)‖ ^ 2
      = 2 - 2 * Real.cos (a - b) := by
    rw [← Complex.normSq_eq_norm_sq, Complex.normSq_apply, Real.cos_sub]
    simp only [Complex.sub_re, Complex.sub_im, Complex.exp_ofReal_mul_I_re,
      Complex.exp_ofReal_mul_I_im]
    linear_combination Real.sin_sq_add_cos_sq a + Real.sin_sq_add_cos_sq b
  have hc := Real.one_sub_sq_div_two_le_cos (x := a - b)
  have hn := norm_nonneg (Complex.exp (a * Complex.I) - Complex.exp (b * Complex.I))
  have ha := abs_nonneg (a - b)
  by_contra h
  have h' := not_le.mp h
  nlinarith [mul_pos (sub_pos.mpr h') (by linarith :
    0 < ‖Complex.exp (a * Complex.I) - Complex.exp (b * Complex.I)‖ + |a - b|), sq_abs (a - b)]

theorem dist_polar (y z : ℂ) :
    dist y z ≤ |‖y‖ - ‖z‖| + ‖z‖ * |Complex.arg y - Complex.arg z| := by
  have hy := Complex.norm_mul_exp_arg_mul_I y
  have hz := Complex.norm_mul_exp_arg_mul_I z
  have e1 : y - z = ((‖y‖ - ‖z‖ : ℝ) : ℂ) * Complex.exp (Complex.arg y * Complex.I)
      + (‖z‖ : ℂ) * (Complex.exp (Complex.arg y * Complex.I)
        - Complex.exp (Complex.arg z * Complex.I)) := by
    push_cast
    linear_combination hz - hy
  rw [dist_eq_norm, e1]
  refine (norm_add_le _ _).trans (add_le_add ?_ ?_)
  · rw [norm_mul, Complex.norm_exp_ofReal_mul_I, mul_one, Complex.norm_real, Real.norm_eq_abs]
  · rw [norm_mul, Complex.norm_real, norm_norm]
    exact mul_le_mul_of_nonneg_left (exp_sub_exp_le _ _) (norm_nonneg z)

/-- Ring number of a point, 0, 1, ..., Nr - 1. -/
def ringIdx (R : ℝ) (Nr : ℕ) (y : ℂ) : ℕ := ⌊‖y‖ * Nr / R⌋₊

/-- Sector number of a point, 0, 1, ..., Nt - 1, sectors counted from the direction -π. -/
def secIdx (Nt : ℕ) (y : ℂ) : ℕ := ⌈(Complex.arg y + Real.pi) * Nt / (2 * Real.pi)⌉₊ - 1

/-- Cell i = k Nt + j of the Nr × Nt ring-sector grid. The isometry g sets the first sector and the
sense of rotation (rows down in the notebooks). -/
def ringSector (g : ℂ ≃ₗᵢ[ℝ] ℂ) (R : ℝ) (Nr Nt i : ℕ) : Set ℂ :=
  {y | ‖y‖ < R ∧ ringIdx R Nr (g y) * Nt + secIdx Nt (g y) = i}

theorem pair_inj {n a s k j : ℕ} (hs : s < n) (hj : j < n) (h : a * n + s = k * n + j) :
    a = k ∧ s = j := by
  have hak : a = k := by
    rcases lt_trichotomy a k with h1 | h1 | h1
    · have h2 : (a + 1) * n ≤ k * n := Nat.mul_le_mul_right n h1
      rw [Nat.add_mul, Nat.one_mul] at h2
      omega
    · exact h1
    · have h2 : (k + 1) * n ≤ a * n := Nat.mul_le_mul_right n h1
      rw [Nat.add_mul, Nat.one_mul] at h2
      omega
  subst hak
  exact ⟨rfl, by omega⟩

theorem ringIdx_eq {R : ℝ} (hR : 0 < R) {Nr : ℕ} (hNr : 0 < Nr) (y : ℂ) (k : ℕ) :
    ringIdx R Nr y = k ↔ k * R / Nr ≤ ‖y‖ ∧ ‖y‖ < (k + 1) * R / Nr := by
  have hN : (0 : ℝ) < Nr := by exact_mod_cast hNr
  rw [ringIdx, Nat.floor_eq_iff (by positivity), le_div_iff₀ hR, div_lt_iff₀ hR, div_le_iff₀ hN,
    lt_div_iff₀ hN]

theorem secIdx_eq {Nt : ℕ} (hNt : 0 < Nt) (y : ℂ) (j : ℕ) :
    secIdx Nt y = j ↔ j * (2 * Real.pi / Nt) < Complex.arg y + Real.pi
      ∧ Complex.arg y + Real.pi ≤ (j + 1) * (2 * Real.pi / Nt) := by
  have hN : (0 : ℝ) < Nt := by exact_mod_cast hNt
  have hpi := Real.pi_pos
  have ha : 0 < Complex.arg y + Real.pi := by linarith [Complex.neg_pi_lt_arg y]
  have h0 : 0 < ⌈(Complex.arg y + Real.pi) * Nt / (2 * Real.pi)⌉₊ :=
    Nat.ceil_pos.mpr (by positivity)
  have e1 : secIdx Nt y = j ↔ j < ⌈(Complex.arg y + Real.pi) * Nt / (2 * Real.pi)⌉₊
      ∧ ⌈(Complex.arg y + Real.pi) * Nt / (2 * Real.pi)⌉₊ ≤ j + 1 := by
    unfold secIdx; omega
  rw [e1, Nat.lt_ceil, Nat.ceil_le, lt_div_iff₀ (by positivity), div_le_iff₀ (by positivity),
    mul_div_assoc', mul_div_assoc', div_lt_iff₀ hN, le_div_iff₀ hN]
  push_cast
  exact Iff.rfl

theorem ringIdx_lt {R : ℝ} (hR : 0 < R) {Nr : ℕ} (hNr : 0 < Nr) {y : ℂ} (hy : ‖y‖ < R) :
    ringIdx R Nr y < Nr := by
  have hN : (0 : ℝ) < Nr := by exact_mod_cast hNr
  rw [ringIdx, Nat.floor_lt (by positivity), div_lt_iff₀ hR]
  nlinarith [mul_lt_mul_of_pos_right hy hN]

theorem secIdx_lt {Nt : ℕ} (hNt : 0 < Nt) (y : ℂ) : secIdx Nt y < Nt := by
  have hpi := Real.pi_pos
  have hN : (0 : ℝ) < Nt := by exact_mod_cast hNt
  have h1 : ⌈(Complex.arg y + Real.pi) * Nt / (2 * Real.pi)⌉₊ ≤ Nt := by
    rw [Nat.ceil_le, div_le_iff₀ (by positivity)]
    nlinarith [Complex.arg_le_pi y]
  unfold secIdx; omega

/-- The cells are the ring sectors of the paper: k R/Nr ≤ r < (k+1) R/Nr, j Δθ < θ ≤ (j+1) Δθ. -/
theorem ringSector_eq (g : ℂ ≃ₗᵢ[ℝ] ℂ) {R : ℝ} (hR : 0 < R) {Nr Nt : ℕ} (hNr : 0 < Nr)
    (hNt : 0 < Nt) (k : ℕ) {j : ℕ} (hj : j < Nt) :
    ringSector g R Nr Nt (k * Nt + j) = {y | ‖y‖ < R ∧ (k * R / Nr ≤ ‖y‖ ∧ ‖y‖ < (k + 1) * R / Nr)
      ∧ (j * (2 * Real.pi / Nt) < Complex.arg (g y) + Real.pi
        ∧ Complex.arg (g y) + Real.pi ≤ (j + 1) * (2 * Real.pi / Nt))} := by
  ext y
  have h1 := ringIdx_eq hR hNr (g y) k
  have h2 := secIdx_eq hNt (g y) j
  rw [g.norm_map] at h1
  simp only [ringSector, mem_ofPred_eq, ← h1, ← h2]
  refine and_congr_right fun _ => ⟨fun h => pair_inj (secIdx_lt hNt _) hj h, fun h => ?_⟩
  rw [h.1, h.2]

/-- They form a finite measurable partition of the disc. -/
theorem ringSector_grid (g : ℂ ≃ₗᵢ[ℝ] ℂ) {R : ℝ} (hR : 0 < R) {Nr Nt : ℕ} (hNr : 0 < Nr)
    (hNt : 0 < Nt) : Grid R (Nr * Nt) (ringSector g R Nr Nt) where
  meas i := by
    have hg : Measurable fun y : ℂ => Complex.arg (g y) + Real.pi :=
      (Complex.measurable_arg.comp g.continuous.measurable).add_const _
    rw [← Nat.div_add_mod' i Nt, ringSector_eq g hR hNr hNt _ (Nat.mod_lt _ hNt)]
    have m1 : MeasurableSet {y : ℂ | ‖y‖ < R} := measurableSet_lt measurable_norm measurable_const
    have m2 : MeasurableSet {y : ℂ | ((i / Nt : ℕ) : ℝ) * R / Nr ≤ ‖y‖} :=
      measurableSet_le measurable_const measurable_norm
    have m3 : MeasurableSet {y : ℂ | ‖y‖ < (((i / Nt : ℕ) : ℝ) + 1) * R / Nr} :=
      measurableSet_lt measurable_norm measurable_const
    have m4 : MeasurableSet {y : ℂ | ((i % Nt : ℕ) : ℝ) * (2 * Real.pi / Nt)
        < Complex.arg (g y) + Real.pi} := measurableSet_lt measurable_const hg
    have m5 : MeasurableSet {y : ℂ | Complex.arg (g y) + Real.pi
        ≤ (((i % Nt : ℕ) : ℝ) + 1) * (2 * Real.pi / Nt)} := measurableSet_le hg measurable_const
    exact m1.inter ((m2.inter m3).inter (m4.inter m5))
  disj := fun i _ j _ hij => Set.disjoint_left.mpr fun y hi hj => hij (hi.2.symm.trans hj.2)
  cover := by
    ext y
    simp only [mem_iUnion, Finset.mem_range, mem_ball_zero_iff, exists_prop]
    refine ⟨fun ⟨i, _, hy⟩ => hy.1, fun hy => ⟨_, ?_, hy, rfl⟩⟩
    have h1 : ringIdx R Nr (g y) < Nr := ringIdx_lt hR hNr (by rw [g.norm_map]; exact hy)
    have h2 := secIdx_lt hNt (g y)
    have h3 : (ringIdx R Nr (g y) + 1) * Nt ≤ Nr * Nt := Nat.mul_le_mul_right Nt h1
    rw [Nat.add_mul, Nat.one_mul] at h3
    omega

/-- Diameter of a cell: at most R/Nr + R Δθ. -/
theorem ringSector_mesh (g : ℂ ≃ₗᵢ[ℝ] ℂ) {R : ℝ} (hR : 0 < R) {Nr Nt : ℕ} (hNr : 0 < Nr)
    (hNt : 0 < Nt) {i : ℕ} {y z : ℂ} (hy : y ∈ ringSector g R Nr Nt i)
    (hz : z ∈ ringSector g R Nr Nt i) : dist y z ≤ R / Nr + R * (2 * Real.pi / Nt) := by
  obtain ⟨h1, h2⟩ := pair_inj (secIdx_lt hNt (g y)) (secIdx_lt hNt (g z)) (hy.2.trans hz.2.symm)
  obtain ⟨a1, a2⟩ := (ringIdx_eq hR hNr (g y) _).mp h1
  obtain ⟨b1, b2⟩ := (ringIdx_eq hR hNr (g z) _).mp rfl
  obtain ⟨c1, c2⟩ := (secIdx_eq hNt (g y) _).mp h2
  obtain ⟨d1, d2⟩ := (secIdx_eq hNt (g z) _).mp rfl
  have hzR : ‖g z‖ ≤ R := by rw [g.norm_map]; exact hz.1.le
  rw [← g.dist_map y z]
  refine (dist_polar (g y) (g z)).trans (add_le_add ?_ ?_)
  · have e1 : ((ringIdx R Nr (g z) : ℝ) + 1) * R / Nr
        = (ringIdx R Nr (g z) : ℝ) * R / Nr + R / Nr := by ring
    rw [abs_le]
    constructor <;> linarith
  · refine mul_le_mul hzR ?_ (abs_nonneg _) hR.le
    rw [abs_le]
    constructor <;> linarith

/-- Mệnh đề md:lech, lower bound, on every ring-sector grid with enough rings and sectors. -/
theorem vertex_offset_attained_ringSector {f : ℝ → ℝ} {R M L β α σ : ℝ} {A Ω : Set ℂ} {x e : ℂ}
    (g : ℂ ≃ₗᵢ[ℝ] ℂ) (h : Weight f R M L) (hR : 0 < R) (hL : 0 ≤ L)
    (hlow : ∀ s r, 0 ≤ s → s ≤ r → r ≤ R → f s ≤ f r + L * (r - s))
    (hα : Corner β α σ) (hA : IsCorner A β α) (hΩ : WallsLonger Ω A x e R) {η : ℝ}
    (hη : 0 < η) :
    ∃ N : ℕ, ∀ Nr Nt : ℕ, N ≤ Nr → N ≤ Nt →
      (|(fr β e).im| + |(fr (β + α) e).im|) * (∫ r in (0 : ℝ)..R, f r)
          - (M / σ + L * R + M) * (|(fr β e).im| + |(fr (β + α) e).im|) ^ 2 - η
        ≤ ∑ i ∈ Finset.range (Nr * Nt), |Wcell f Ω (ringSector g R Nr Nt i) (x + e)
            - Wcell f Ω (ringSector g R Nr Nt i) x| := by
  obtain ⟨ρ, hρ, hgrid⟩ := vertex_offset_attained h hR hL hlow hα hA hΩ hη
  have hpi := Real.pi_pos
  refine ⟨⌈(R + R * (2 * Real.pi)) / ρ⌉₊ + 1, fun Nr Nt h1 h2 => ?_⟩
  have hNr : 0 < Nr := by omega
  have hNt : 0 < Nt := by omega
  refine hgrid _ _ (ringSector_grid g hR hNr hNt) fun i _ y hy z hz =>
    (ringSector_mesh g hR hNr hNt hy hz).trans_lt ?_
  obtain ⟨N, hN⟩ : ∃ N : ℝ, N = ⌈(R + R * (2 * Real.pi)) / ρ⌉₊ + 1 := ⟨_, rfl⟩
  have hceil := Nat.le_ceil ((R + R * (2 * Real.pi)) / ρ)
  have hN0 : 0 < N := by rw [hN]; positivity
  have h1' : N ≤ Nr := by rw [hN]; exact_mod_cast h1
  have h2' : N ≤ Nt := by rw [hN]; exact_mod_cast h2
  have s1 : R / Nr ≤ R / N := div_le_div_of_nonneg_left hR.le hN0 h1'
  have s2 : 2 * Real.pi / Nt ≤ 2 * Real.pi / N := div_le_div_of_nonneg_left (by positivity) hN0 h2'
  have s3 : (R + R * (2 * Real.pi)) / N < ρ := by
    rw [div_lt_iff₀ hN0, mul_comm ρ, ← div_lt_iff₀ hρ, hN]
    linarith
  calc R / Nr + R * (2 * Real.pi / Nt) ≤ R / N + R * (2 * Real.pi / N) :=
        add_le_add s1 (mul_le_mul_of_nonneg_left s2 hR.le)
    _ = (R + R * (2 * Real.pi)) / N := by ring
    _ < ρ := s3

/-! ## H. How much W may change before the true vertex leaves the K nearest -/

/-- d is any symmetric function with the triangle inequality: ℓ¹ (heading known) or the minimum over
sector shifts (dRot_comm, dRot_triangle in Feature1Plus.lean). If the query vector is within ε of
the true reference r t and fewer than K other references are within 2ε of r t, then fewer than K
others are at least as close to the query: r t is among the K nearest, however ties are broken. -/
theorem true_in_K_nearest {X ι : Type*} (d : X → X → ℝ) (hsymm : ∀ a b, d a b = d b a)
    (htri : ∀ a b c, d a c ≤ d a b + d b c) (s : Finset ι) (r : ι → X) (t : ι) (q : X) {ε : ℝ}
    {K : ℕ} (hq : d q (r t) ≤ ε)
    (hsep : {i ∈ (s : Set ι) | i ≠ t ∧ d (r i) (r t) ≤ 2 * ε}.ncard < K) :
    {i ∈ (s : Set ι) | i ≠ t ∧ d q (r i) ≤ d q (r t)}.ncard < K := by
  refine lt_of_le_of_lt (Set.ncard_le_ncard ?_ (s.finite_toSet.subset (Set.sep_subset _ _))) hsep
  rintro i ⟨hi, hne, hle⟩
  refine ⟨hi, hne, ?_⟩
  have h1 := htri (r i) q (r t)
  rw [hsymm (r i) q] at h1
  linarith

/-- Half the gap cannot be improved: a query displaced by exactly g/2 towards a reference at
distance g is already as close to that one as to the true one. -/
theorem half_gap_sharp {g : ℝ} (hg : 0 < g) : |g / 2 - 0| = g / 2 ∧ |g / 2 - g| ≤ |g / 2 - 0| := by
  have h1 : |g / 2 - 0| = g / 2 := by rw [sub_zero, abs_of_pos (by linarith)]
  refine ⟨h1, ?_⟩
  rw [h1, show g / 2 - g = -(g / 2) by ring, abs_neg, abs_of_pos (by linarith)]

/-- Vertex offset and candidate list together: a vertex placed at x + e still has the true map
vertex among its K nearest when fewer than K other map vertices have a vector within
2 ((w₁+w₂) F1 + C (w₁+w₂)²) of W(x). -/
theorem vertex_offset_K_nearest {ι : Type*} {f : ℝ → ℝ} {R M L β α σ : ℝ} {A Ω : Set ℂ} {x e : ℂ}
    {N : ℕ} {c : ℕ → Set ℂ} (h : Weight f R M L) (hR : 0 < R) (hL : 0 ≤ L) (hα : Corner β α σ)
    (hA : IsCorner A β α) (hΩ : WallsLonger Ω A x e R) (hc : Grid R N c) (s : Finset ι)
    (r : ι → ℕ → ℝ) (t : ι) (ht : r t = fun i => Wcell f Ω (c i) x) {K : ℕ}
    (hsep : {j ∈ (s : Set ι) | j ≠ t ∧ ∑ i ∈ Finset.range N, |r j i - r t i|
      ≤ 2 * ((|(fr β e).im| + |(fr (β + α) e).im|) * (∫ r in (0 : ℝ)..R, f r)
        + (M / σ + L * R) * (|(fr β e).im| + |(fr (β + α) e).im|) ^ 2)}.ncard < K) :
    {j ∈ (s : Set ι) | j ≠ t ∧ ∑ i ∈ Finset.range N, |Wcell f Ω (c i) (x + e) - r j i|
      ≤ ∑ i ∈ Finset.range N, |Wcell f Ω (c i) (x + e) - r t i|}.ncard < K := by
  refine true_in_K_nearest (fun a b : ℕ → ℝ => ∑ i ∈ Finset.range N, |a i - b i|)
    (fun a b => Finset.sum_congr rfl fun i _ => abs_sub_comm _ _)
    (fun a b c => by
      rw [← Finset.sum_add_distrib]
      exact Finset.sum_le_sum fun i _ => abs_sub_le _ _ _)
    s r t (fun i => Wcell f Ω (c i) (x + e)) ?_ hsep
  rw [ht]
  exact vertex_offset_upper h hR hL hα hA hΩ hc

/-! ## I. Obstacles -/

/-- Cross product; cross a y = ‖a‖ times the coordinate of y normal to the direction of a. -/
def cross (a y : ℂ) : ℝ := a.re * y.im - a.im * y.re

theorem cross_eq (a y : ℂ) : cross a y = ‖a‖ * (fr (Complex.arg a) y).im := by
  rw [fr_im, cross]
  linear_combination (-y.im) * Complex.norm_mul_cos_arg a + y.re * Complex.norm_mul_sin_arg a

theorem abs_cross_le (a y : ℂ) : |cross a y| ≤ ‖a‖ * ‖y‖ := by
  rw [cross_eq, abs_mul, abs_norm]
  exact mul_le_mul_of_nonneg_left (wall_le_norm _ _) (norm_nonneg a)

/-- Shadow behind the obstacle edge [a, b] seen from 0: three half-planes. -/
def shadow (a b : ℂ) : Set ℂ :=
  {y | 0 ≤ cross a y ∧ 0 ≤ cross y b ∧ cross a b ≤ cross a y + cross y b}

/-- The line of sight from 0 to y meets the edge [a, b] exactly when y is in the shadow. -/
theorem mem_shadow_iff {a b : ℂ} (hD : 0 < cross a b) (y : ℂ) :
    y ∈ shadow a b ↔ ¬Disjoint (segment ℝ 0 y) (segment ℝ a b) := by
  rw [Set.not_disjoint_iff]
  constructor
  · rintro ⟨h1, h2, h3⟩
    have hS : 0 < cross a y + cross y b := hD.trans_le h3
    have key : ((cross y b / (cross a y + cross y b) : ℝ) • a
        + (cross a y / (cross a y + cross y b) : ℝ) • b : ℂ)
        = (cross a b / (cross a y + cross y b) : ℝ) • y := by
      have k1 : cross y b * a.re + cross a y * b.re = cross a b * y.re := by unfold cross; ring
      have k2 : cross y b * a.im + cross a y * b.im = cross a b * y.im := by unfold cross; ring
      apply Complex.ext
      · simp only [Complex.add_re, Complex.smul_re, smul_eq_mul]
        rw [div_mul_eq_mul_div, div_mul_eq_mul_div, div_mul_eq_mul_div, ← add_div, k1]
      · simp only [Complex.add_im, Complex.smul_im, smul_eq_mul]
        rw [div_mul_eq_mul_div, div_mul_eq_mul_div, div_mul_eq_mul_div, ← add_div, k2]
    refine ⟨(cross a b / (cross a y + cross y b) : ℝ) • y,
      ⟨1 - cross a b / (cross a y + cross y b), cross a b / (cross a y + cross y b), ?_, ?_, ?_, ?_⟩,
      ⟨cross y b / (cross a y + cross y b), cross a y / (cross a y + cross y b), ?_, ?_, ?_, key⟩⟩
    · rw [sub_nonneg, div_le_one hS]; exact h3
    · positivity
    · ring
    · rw [smul_zero, zero_add]
    · positivity
    · positivity
    · rw [← add_div, add_comm, div_self hS.ne']
  · rintro ⟨z, ⟨u, t, hu, ht, hut, hz1⟩, ⟨v, s, hv, hs, hvs, hz2⟩⟩
    rw [smul_zero, zero_add] at hz1
    have e1 : t * y.re = v * a.re + s * b.re := by
      have := congrArg Complex.re (hz1.trans hz2.symm)
      simpa only [Complex.add_re, Complex.smul_re, smul_eq_mul] using this
    have e2 : t * y.im = v * a.im + s * b.im := by
      have := congrArg Complex.im (hz1.trans hz2.symm)
      simpa only [Complex.add_im, Complex.smul_im, smul_eq_mul] using this
    have k1 : t * cross a y = s * cross a b := by
      unfold cross; linear_combination a.re * e2 - a.im * e1
    have k2 : t * cross y b = v * cross a b := by
      unfold cross; linear_combination b.im * e1 - b.re * e2
    have ht0 : 0 < t := by
      rcases ht.lt_or_eq with h | h
      · exact h
      · rw [← h, zero_mul] at k1 k2
        have : (v + s) * cross a b = 0 := by linarith
        rw [hvs, one_mul] at this
        linarith
    have p1 : 0 ≤ cross a y := by
      by_contra h
      nlinarith [mul_neg_of_pos_of_neg ht0 (not_le.mp h), mul_nonneg hs hD.le]
    have p2 : 0 ≤ cross y b := by
      by_contra h
      nlinarith [mul_neg_of_pos_of_neg ht0 (not_le.mp h), mul_nonneg hv hD.le]
    refine ⟨p1, p2, ?_⟩
    have k3 : t * (cross a y + cross y b) = cross a b := by
      rw [mul_add, k1, k2, ← add_mul, add_comm s v, hvs, one_mul]
    nlinarith [mul_nonneg hu (add_nonneg p1 p2)]

theorem cross_shift (a b e : ℂ) : cross (a - e) (b - e) = cross a b - cross e (b - a) := by
  simp only [cross, Complex.sub_re, Complex.sub_im]; ring

/-- Moving the viewpoint by less than its distance to the line of the edge keeps it on its side. -/
theorem cross_shift_pos {a b e : ℂ} (h : ‖e‖ * ‖b - a‖ < cross a b) :
    0 < cross a b ∧ 0 < cross (a - e) (b - e) := by
  have h1 := (abs_le.mp (abs_cross_le e (b - a))).2
  refine ⟨lt_of_le_of_lt (by positivity) h, ?_⟩
  rw [cross_shift]; linarith

/-- When the viewpoint moves by e the shadow of an edge only changes near the two sight lines
through its ends and near the edge line. -/
theorem shadow_change {R : ℝ} (a b e y : ℂ) (hy : ‖y‖ < R)
    (hne : ¬(y ∈ shadow (a - e) (b - e) ↔ y ∈ shadow a b)) :
    |cross a y| ≤ ‖e‖ * R ∨ |cross b y| ≤ ‖e‖ * R ∨
      -cross (b - a) y ∈ uIcc (cross a b) (cross a b - cross e (b - a)) := by
  by_contra hcon
  push Not at hcon
  obtain ⟨h1, h2, h3⟩ := hcon
  have hc : |cross e y| ≤ ‖e‖ * R :=
    (abs_cross_le e y).trans (mul_le_mul_of_nonneg_left hy.le (norm_nonneg e))
  have e1 : cross (a - e) y = cross a y - cross e y := by
    simp only [cross, Complex.sub_re, Complex.sub_im]; ring
  have e2 : cross y (b - e) = cross y b + cross e y := by
    simp only [cross, Complex.sub_re, Complex.sub_im]; ring
  have e3 : cross b y = -cross y b := by unfold cross; ring
  have e4 : -cross (b - a) y = cross a y + cross y b := by
    simp only [cross, Complex.sub_re, Complex.sub_im]; ring
  rw [e3, abs_neg] at h2
  rw [e4] at h3
  apply hne
  simp only [shadow, mem_ofPred_eq, cross_shift, e1, e2]
  generalize cross a y = P at *
  generalize cross y b = Q at *
  generalize cross e y = c at *
  generalize cross a b = D at *
  generalize cross e (b - a) = m at *
  have hc' := abs_le.mp hc
  have q1 : 0 ≤ P - c ↔ 0 ≤ P := by
    rcases lt_abs.mp h1 with h | h
    · exact ⟨fun _ => by linarith, fun _ => by linarith⟩
    · exact ⟨fun _ => by linarith, fun _ => by linarith⟩
  have q2 : 0 ≤ Q + c ↔ 0 ≤ Q := by
    rcases lt_abs.mp h2 with h | h
    · exact ⟨fun _ => by linarith, fun _ => by linarith⟩
    · exact ⟨fun _ => by linarith, fun _ => by linarith⟩
  have q3 : D - m ≤ P - c + (Q + c) ↔ D ≤ P + Q := by
    rw [mem_uIcc] at h3
    constructor
    · intro h
      by_contra h'
      exact h3 (Or.inr ⟨by linarith, by linarith [not_le.mp h']⟩)
    · intro h
      by_contra h'
      exact h3 (Or.inl ⟨h, by linarith [not_le.mp h']⟩)
  rw [q1, q2, q3]

/-- Weighted mass of the part of the disc whose coordinate normal to a line lies in J. -/
theorem chord_mass {f : ℝ → ℝ} {R M L : ℝ} (h : Weight f R M L) (hR : 0 < R) (γ : ℝ)
    {J : Set ℝ}
    (hJ : MeasurableSet J) :
    ∫⁻ y : ℂ, {y : ℂ | ‖y‖ < R ∧ (fr γ y).im ∈ J}.indicator (fun y => ENNReal.ofReal (f ‖y‖)) y
      ≤ ENNReal.ofReal (2 * R * M) * volume J := by
  have hM := h.M_nonneg hR
  obtain ⟨G, hG⟩ : ∃ G : ℝ × ℝ → ℝ≥0∞,
      G = (Ioo (-R) R ×ˢ J).indicator fun _ => ENNReal.ofReal M := ⟨_, rfl⟩
  have hGm : Measurable G := by
    rw [hG]; exact measurable_const.indicator (measurableSet_Ioo.prod hJ)
  have hpt : ∀ y : ℂ, {y : ℂ | ‖y‖ < R ∧ (fr γ y).im ∈ J}.indicator
      (fun y => ENNReal.ofReal (f ‖y‖)) y ≤ G ((fr γ y).re, (fr γ y).im) := by
    intro y
    by_cases hy : ‖y‖ < R ∧ (fr γ y).im ∈ J
    · have hre : |(fr γ y).re| < R :=
        ((Complex.abs_re_le_norm _).trans (norm_fr γ y).le).trans_lt hy.1
      have hm : ((fr γ y).re, (fr γ y).im) ∈ Ioo (-R) R ×ˢ J := ⟨abs_lt.mp hre, hy.2⟩
      rw [indicator_of_mem (show y ∈ {y : ℂ | ‖y‖ < R ∧ (fr γ y).im ∈ J} from hy), hG,
        indicator_of_mem hm]
      exact ENNReal.ofReal_le_ofReal (h.le _ (norm_nonneg y) hy.1.le)
    · rw [indicator_of_notMem (show y ∉ {y : ℂ | ‖y‖ < R ∧ (fr γ y).im ∈ J} from hy)]
      exact zero_le
  refine (lintegral_mono hpt).trans ?_
  rw [lintegral_frame γ hGm]
  have inner : ∀ u : ℝ, ∫⁻ s : ℝ, G (s, u)
      = J.indicator (fun _ => ENNReal.ofReal (2 * R * M)) u := by
    intro u
    by_cases hu : u ∈ J
    · have e1 : ∀ s : ℝ, G (s, u) = (Ioo (-R) R).indicator (fun _ => ENNReal.ofReal M) s := by
        intro s
        by_cases hs : s ∈ Ioo (-R) R
        · rw [hG, indicator_of_mem hs, indicator_of_mem (show (s, u) ∈ Ioo (-R) R ×ˢ J from ⟨hs, hu⟩)]
        · rw [hG, indicator_of_notMem hs,
            indicator_of_notMem (show (s, u) ∉ Ioo (-R) R ×ˢ J from fun hh => hs hh.1)]
      rw [lintegral_congr e1, lintegral_indicator measurableSet_Ioo, setLIntegral_const,
        Real.volume_Ioo, ← ENNReal.ofReal_mul hM, indicator_of_mem hu]
      congr 1; ring
    · rw [indicator_of_notMem hu]
      refine (lintegral_congr fun s => ?_).trans lintegral_zero
      rw [hG]
      exact indicator_of_notMem (fun hh : (s, u) ∈ Ioo (-R) R ×ˢ J => hu hh.2) _
  rw [lintegral_congr inner, lintegral_indicator hJ, setLIntegral_const]

theorem measurable_cross_left (a : ℂ) : Measurable fun y : ℂ => cross a y := by
  unfold cross
  exact (Complex.measurable_im.const_mul _).sub (Complex.measurable_re.const_mul _)

theorem measurable_cross_right (b : ℂ) : Measurable fun y : ℂ => cross y b := by
  unfold cross
  exact (Complex.measurable_re.mul_const _).sub (Complex.measurable_im.mul_const _)

theorem measurableSet_shadow (a b : ℂ) : MeasurableSet (shadow a b) := by
  have m1 : MeasurableSet {y : ℂ | 0 ≤ cross a y} :=
    measurableSet_le measurable_const (measurable_cross_left a)
  have m2 : MeasurableSet {y : ℂ | 0 ≤ cross y b} :=
    measurableSet_le measurable_const (measurable_cross_right b)
  have m3 : MeasurableSet {y : ℂ | cross a b ≤ cross a y + cross y b} :=
    measurableSet_le measurable_const ((measurable_cross_left a).add (measurable_cross_right b))
  exact m1.inter (m2.inter m3)

/-- Points of the disc hidden by the edge from exactly one of the two viewpoints. -/
def shadowDiff (R : ℝ) (a b e : ℂ) : Set ℂ :=
  {y | ‖y‖ < R ∧ ¬(y ∈ shadow (a - e) (b - e) ↔ y ∈ shadow a b)}

theorem measurableSet_shadowDiff (R : ℝ) (a b e : ℂ) : MeasurableSet (shadowDiff R a b e) := by
  have m1 : MeasurableSet {y : ℂ | ‖y‖ < R} := measurableSet_lt measurable_norm measurable_const
  have m2 := measurableSet_shadow (a - e) (b - e)
  have m3 := measurableSet_shadow a b
  have e1 : shadowDiff R a b e = {y : ℂ | ‖y‖ < R} ∩ ((shadow (a - e) (b - e) \ shadow a b)
      ∪ (shadow a b \ shadow (a - e) (b - e))) := by
    ext y
    by_cases h1 : y ∈ shadow (a - e) (b - e) <;> by_cases h2 : y ∈ shadow a b <;>
      simp [shadowDiff, h1, h2]
  rw [e1]
  exact m1.inter ((m2.diff m3).union (m3.diff m2))

/-- Change caused by one obstacle edge [a, b] (positions relative to the vertex):
2 R M (2 R |e| / |a| + 2 R |e| / |b| + |e · n|), n the unit normal of the edge. -/
def edgeTerm (R M : ℝ) (e a b : ℂ) : ℝ :=
  2 * R * M * (2 * (‖e‖ * R / ‖a‖) + 2 * (‖e‖ * R / ‖b‖) + |(fr (Complex.arg (b - a)) e).im|)

theorem edgeTerm_nonneg {R M : ℝ} (hR : 0 < R) (hM : 0 ≤ M) (e a b : ℂ) :
    0 ≤ edgeTerm R M e a b := by unfold edgeTerm; positivity

theorem shadow_mass {f : ℝ → ℝ} {R M L : ℝ} (h : Weight f R M L) (hR : 0 < R) {a b : ℂ} (e : ℂ)
    (hD : 0 < cross a b) :
    ∫⁻ y, (shadowDiff R a b e).indicator (fun y => ENNReal.ofReal (f ‖y‖)) y
      ≤ ENNReal.ofReal (edgeTerm R M e a b) := by
  have hM := h.M_nonneg hR
  have ha : 0 < ‖a‖ := by
    rw [norm_pos_iff]; rintro rfl; simp [cross] at hD
  have hb : 0 < ‖b‖ := by
    rw [norm_pos_iff]; rintro rfl; simp [cross] at hD
  have hba : 0 < ‖b - a‖ := by
    rw [norm_pos_iff, sub_ne_zero]; rintro rfl
    have : cross b b = 0 := by unfold cross; ring
    linarith
  obtain ⟨F, hF⟩ : ∃ F : ℂ → ℝ≥0∞, F = fun y => ENNReal.ofReal (f ‖y‖) := ⟨_, rfl⟩
  have hFm : Measurable F := by
    rw [hF]; exact ENNReal.measurable_ofReal.comp (h.meas.comp measurable_norm)
  obtain ⟨S, hS⟩ : ∃ S : ℝ → Set ℝ → Set ℂ,
      S = fun γ J => {y : ℂ | ‖y‖ < R ∧ (fr γ y).im ∈ J} := ⟨_, rfl⟩
  have hSm : ∀ γ J, MeasurableSet J → MeasurableSet (S γ J) := by
    intro γ J hJ
    have m1 : MeasurableSet {y : ℂ | ‖y‖ < R} := measurableSet_lt measurable_norm measurable_const
    rw [hS]
    exact m1.inter ((Complex.measurable_im.comp (measurable_fr γ)) hJ)
  have near : ∀ v y : ℂ, 0 < ‖v‖ → |cross v y| ≤ ‖e‖ * R →
      (fr (Complex.arg v) y).im ∈ Icc (-(‖e‖ * R / ‖v‖)) (‖e‖ * R / ‖v‖) := by
    intro v y hv hc
    rw [cross_eq, abs_mul, abs_norm, mul_comm, ← le_div_iff₀ hv] at hc
    exact abs_le.mp hc
  have hvol : ∀ v : ℂ, volume (Icc (-(‖e‖ * R / ‖v‖)) (‖e‖ * R / ‖v‖))
      = ENNReal.ofReal (2 * (‖e‖ * R / ‖v‖)) := by
    intro v; rw [Real.volume_Icc]; congr 1; ring
  obtain ⟨J, hJ⟩ : ∃ J : Set ℝ,
      J = uIcc (-(cross a b / ‖b - a‖)) (-(cross a b / ‖b - a‖) - (fr (Complex.arg (b - a)) e).im) :=
    ⟨_, rfl⟩
  have hJm : MeasurableSet J := by rw [hJ]; exact measurableSet_uIcc
  have hJv : volume J = ENNReal.ofReal |(fr (Complex.arg (b - a)) e).im| := by
    rw [hJ, uIcc, Real.volume_Icc]
    change ENNReal.ofReal (max _ _ - min _ _) = _
    rw [max_sub_min_eq_abs, ← abs_neg]
    congr 2; ring
  have hthird : ∀ y : ℂ,
      -cross (b - a) y ∈ uIcc (cross a b) (cross a b - cross e (b - a)) →
      (fr (Complex.arg (b - a)) y).im ∈ J := by
    intro y hy
    have e1 : cross e (b - a) = -(‖b - a‖ * (fr (Complex.arg (b - a)) e).im) := by
      rw [← cross_eq]; unfold cross; ring
    rw [e1, cross_eq (b - a) y] at hy
    have e2 : cross a b = ‖b - a‖ * (cross a b / ‖b - a‖) := by field_simp
    rw [e2] at hy
    rw [hJ]
    generalize cross a b / ‖b - a‖ = D at hy ⊢
    generalize (fr (Complex.arg (b - a)) y).im = p at hy ⊢
    generalize (fr (Complex.arg (b - a)) e).im = m at hy ⊢
    generalize ‖b - a‖ = l at hy hba
    rw [mem_uIcc] at hy ⊢
    rcases hy with ⟨h1, h2⟩ | ⟨h1, h2⟩
    · refine Or.inr ⟨?_, ?_⟩
      · exact le_of_mul_le_mul_left (by linarith : l * (-D - m) ≤ l * p) hba
      · exact le_of_mul_le_mul_left (by linarith : l * p ≤ l * -D) hba
    · refine Or.inl ⟨?_, ?_⟩
      · exact le_of_mul_le_mul_left (by linarith : l * -D ≤ l * p) hba
      · exact le_of_mul_le_mul_left (by linarith : l * p ≤ l * (-D - m)) hba
  have hpt : ∀ y, (shadowDiff R a b e).indicator F y
      ≤ (S (Complex.arg a) (Icc (-(‖e‖ * R / ‖a‖)) (‖e‖ * R / ‖a‖))).indicator F y
        + ((S (Complex.arg b) (Icc (-(‖e‖ * R / ‖b‖)) (‖e‖ * R / ‖b‖))).indicator F y
          + (S (Complex.arg (b - a)) J).indicator F y) := by
    intro y
    by_cases hy : y ∈ shadowDiff R a b e
    · rw [indicator_of_mem hy]
      rcases shadow_change a b e y hy.1 hy.2 with h1 | h1 | h1
      · rw [indicator_of_mem (show y ∈ S _ (Icc (-(‖e‖ * R / ‖a‖)) (‖e‖ * R / ‖a‖)) by
          rw [hS]; exact ⟨hy.1, near a y ha h1⟩)]
        exact le_add_right le_rfl
      · rw [indicator_of_mem (show y ∈ S _ (Icc (-(‖e‖ * R / ‖b‖)) (‖e‖ * R / ‖b‖)) by
          rw [hS]; exact ⟨hy.1, near b y hb h1⟩)]
        exact le_add_left (le_add_right le_rfl)
      · rw [indicator_of_mem (show y ∈ S (Complex.arg (b - a)) J by
          rw [hS]; exact ⟨hy.1, hthird y h1⟩)]
        exact le_add_left (le_add_left le_rfl)
    · rw [indicator_of_notMem hy]; exact zero_le
  have cm : ∀ γ (J' : Set ℝ), MeasurableSet J' →
      ∫⁻ y, (S γ J').indicator F y ≤ ENNReal.ofReal (2 * R * M) * volume J' := by
    intro γ J' hJ'
    rw [hS, hF]
    exact chord_mass h hR γ hJ'
  have hRM : 0 ≤ 2 * R * M := by positivity
  rw [← hF]
  refine (lintegral_mono hpt).trans ?_
  rw [lintegral_add_left (hFm.indicator (hSm _ _ measurableSet_Icc)),
    lintegral_add_left (hFm.indicator (hSm _ _ measurableSet_Icc))]
  refine (add_le_add (cm _ _ measurableSet_Icc)
    (add_le_add (cm _ _ measurableSet_Icc) (cm _ _ hJm))).trans (le_of_eq ?_)
  rw [hvol, hvol, hJv, ← mul_add, ← mul_add, ← ENNReal.ofReal_add (by positivity) (by positivity),
    ← ENNReal.ofReal_add (by positivity) (by positivity), ← ENNReal.ofReal_mul hRM, edgeTerm]
  congr 1; ring

section Obstacles
variable {ι : Type*} (s : Finset ι) (p q : ι → ℂ)

/-- z is visible from x: the line of sight meets none of the obstacle edges [p m, q m]. -/
def Visible (x z : ℂ) : Prop := ∀ m ∈ s, Disjoint (segment ℝ x z) (segment ℝ (p m) (q m))

/-- A closed obstacle whose boundary is covered by the edges (any union of polygons) hides exactly
what its edges hide, for a viewpoint outside it. -/
theorem visible_iff_polygon {O : Set ℂ} (hO : ∀ m ∈ s, segment ℝ (p m) (q m) ⊆ O)
    (hfr : frontier O ⊆ ⋃ m ∈ s, segment ℝ (p m) (q m)) {x : ℂ} (hx : x ∉ O) (z : ℂ) :
    Visible s p q x z ↔ Disjoint (segment ℝ x z) O := by
  constructor
  · intro hv
    by_contra hd
    obtain ⟨u, hu1, hu2⟩ := Set.not_disjoint_iff.mp hd
    have hno : ∀ v ∈ segment ℝ x z, v ∉ frontier O := by
      intro v hv1 hv2
      obtain ⟨m, hm, hvm⟩ := Set.mem_iUnion₂.mp (hfr hv2)
      exact Set.disjoint_left.mp (hv m hm) hv1 hvm
    have hin : ∀ v ∈ segment ℝ x z, v ∈ closure O → v ∈ interior O := by
      intro v hv1 hv2
      by_contra hv3
      exact hno v hv1 ⟨hv2, hv3⟩
    have hx1 := left_mem_segment ℝ x z
    obtain ⟨v, _, hv1, hv2⟩ := (convex_segment x z).isPreconnected (interior O) (closure O)ᶜ
      isOpen_interior isClosed_closure.isOpen_compl
      (fun v hv1 => (em (v ∈ closure O)).imp (hin v hv1) id)
      ⟨u, hu1, hin u hu1 (subset_closure hu2)⟩
      ⟨x, hx1, fun hh => hx (interior_subset (hin x hx1 hh))⟩
    exact hv2 (subset_closure (interior_subset hv1))
  · exact fun hd m hm => hd.mono_right (hO m hm)

theorem mem_segment_shift (x a b z : ℂ) :
    x + z ∈ segment ℝ (x + a) (x + b) ↔ z ∈ segment ℝ a b := by
  have key : ∀ u v : ℝ, u + v = 1 → u • (x + a) + v • (x + b) = x + (u • a + v • b) := by
    intro u v huv
    have : u • (x + a) + v • (x + b) = (u + v) • x + (u • a + v • b) := by module
    rw [this, huv, one_smul]
  constructor
  · rintro ⟨u, v, hu, hv, huv, h⟩
    rw [key u v huv] at h
    exact ⟨u, v, hu, hv, huv, add_left_cancel h⟩
  · rintro ⟨u, v, hu, hv, huv, h⟩
    exact ⟨u, v, hu, hv, huv, by rw [key u v huv, h]⟩

/-- Visible part in coordinates relative to the viewpoint. -/
def vis (a b : ι → ℂ) : Set ℂ := {y | ∀ m ∈ s, y ∉ shadow (a m) (b m)}

theorem visible_iff_vis {x : ℂ} (hf : ∀ m ∈ s, 0 < cross (p m - x) (q m - x)) (y : ℂ) :
    Visible s p q x (x + y) ↔ y ∈ vis s (fun m => p m - x) (fun m => q m - x) := by
  refine forall₂_congr fun m hm => ?_
  rw [mem_shadow_iff (hf m hm), not_not, Set.disjoint_left, Set.disjoint_left]
  have t1 := mem_segment_shift x 0 y
  have t2 := mem_segment_shift x (p m - x) (q m - x)
  rw [add_zero] at t1
  rw [add_sub_cancel, add_sub_cancel] at t2
  constructor
  · exact fun hd z hz1 hz2 => hd ((t1 z).mpr hz1) ((t2 z).mpr hz2)
  · intro hd z hz1 hz2
    rw [show z = x + (z - x) by ring] at hz1 hz2
    exact hd ((t1 _).mp hz1) ((t2 _).mp hz2)

theorem measurableSet_vis (a b : ι → ℂ) : MeasurableSet (vis s a b) := by
  have e1 : vis s a b = ⋂ m ∈ s, (shadow (a m) (b m))ᶜ := by
    ext y; simp [vis]
  rw [e1]
  exact Finset.measurableSet_biInter s fun m _ => (measurableSet_shadow _ _).compl

/-- L¹ change of the visible house: the wall term plus one term per obstacle edge. -/
theorem L1_obstacles {f : ℝ → ℝ} {R M L β α σ : ℝ} (h : Weight f R M L) (hR : 0 < R) (hL : 0 ≤ L)
    (hα : Corner β α σ) {A : Set ℂ} (hA : IsCorner A β α) (e : ℂ) (a b : ι → ℂ)
    (hD : ∀ m ∈ s, 0 < cross (a m) (b m)) :
    ∫ y in Metric.ball 0 R, |(vis s (fun m => a m - e) (fun m => b m - e)).indicator (dens f A e) y
        - (vis s a b).indicator (dens f A 0) y|
      ≤ ((|(fr β e).im| + |(fr (β + α) e).im|) * (∫ r in (0 : ℝ)..R, f r)
        + (M / σ + L * R) * (|(fr β e).im| + |(fr (β + α) e).im|) ^ 2)
        + ∑ m ∈ s, edgeTerm R M e (a m) (b m) := by
  have hM := h.M_nonneg hR
  have hσ := hα.pos
  have hF0 : 0 ≤ ∫ r in (0 : ℝ)..R, f r :=
    intervalIntegral.integral_nonneg hR.le fun r hr => h.nonneg r hr.1 hr.2
  have hE : ∀ m ∈ s, 0 ≤ edgeTerm R M e (a m) (b m) := fun m _ => edgeTerm_nonneg hR hM _ _ _
  obtain ⟨V₁, hV₁⟩ : ∃ V, V = vis s (fun m => a m - e) (fun m => b m - e) := ⟨_, rfl⟩
  obtain ⟨V₀, hV₀⟩ : ∃ V, V = vis s a b := ⟨_, rfl⟩
  have m₁ : MeasurableSet V₁ := by rw [hV₁]; exact measurableSet_vis s _ _
  have m₀ : MeasurableSet V₀ := by rw [hV₀]; exact measurableSet_vis s _ _
  have hi : IntegrableOn (fun y => |V₁.indicator (dens f A e) y - V₀.indicator (dens f A 0) y|)
      (Metric.ball 0 R) volume :=
    ((Integrable.indicator (dens_integrableOn h hA.measurableSet e) m₁).sub
      (Integrable.indicator (dens_integrableOn h hA.measurableSet 0) m₀)).abs
  obtain ⟨F, hF⟩ : ∃ F : ℂ → ℝ≥0∞, F = fun y => ENNReal.ofReal (f ‖y‖) := ⟨_, rfl⟩
  have hFm : Measurable F := by
    rw [hF]; exact ENNReal.measurable_ofReal.comp (h.meas.comp measurable_norm)
  rw [← hV₁, ← hV₀]
  refine (ENNReal.ofReal_le_ofReal_iff (add_nonneg (by positivity) (Finset.sum_nonneg hE))).mp ?_
  rw [ofReal_integral_eq_lintegral_ofReal hi (Filter.Eventually.of_forall fun y => abs_nonneg _),
    ← lintegral_indicator measurableSet_ball]
  have hpt : ∀ y, (Metric.ball (0 : ℂ) R).indicator (fun y => ENNReal.ofReal
        |V₁.indicator (dens f A e) y - V₀.indicator (dens f A 0) y|) y
      ≤ (diffSet R β α e).indicator F y
        + ∑ m ∈ s, (shadowDiff R (a m) (b m) e).indicator F y := by
    intro y
    by_cases hy : ‖y‖ < R
    swap
    · rw [indicator_of_notMem (show y ∉ Metric.ball (0 : ℂ) R by simpa using hy)]
      exact zero_le
    rw [indicator_of_mem (show y ∈ Metric.ball (0 : ℂ) R by simpa using hy)]
    have h0 := h.nonneg _ (norm_nonneg y) hy.le
    have hd : ∀ d : ℂ, 0 ≤ dens f A d y ∧ dens f A d y ≤ f ‖y‖ := by
      intro d
      unfold dens
      by_cases hm : y + d ∈ A
      · rw [indicator_of_mem hm, mul_one]; exact ⟨h0, le_rfl⟩
      · rw [indicator_of_notMem hm, mul_zero]; exact ⟨le_rfl, h0⟩
    have hle : ENNReal.ofReal |V₁.indicator (dens f A e) y - V₀.indicator (dens f A 0) y|
        ≤ F y := by
      rw [hF]
      refine ENNReal.ofReal_le_ofReal ?_
      have b1 : 0 ≤ V₁.indicator (dens f A e) y ∧ V₁.indicator (dens f A e) y ≤ f ‖y‖ := by
        by_cases hv : y ∈ V₁
        · rw [indicator_of_mem hv]; exact hd e
        · rw [indicator_of_notMem hv]; exact ⟨le_rfl, h0⟩
      have b0 : 0 ≤ V₀.indicator (dens f A 0) y ∧ V₀.indicator (dens f A 0) y ≤ f ‖y‖ := by
        by_cases hv : y ∈ V₀
        · rw [indicator_of_mem hv]; exact hd 0
        · rw [indicator_of_notMem hv]; exact ⟨le_rfl, h0⟩
      rw [abs_le]
      constructor <;> linarith [b1.1, b1.2, b0.1, b0.2]
    by_cases hw : y ∈ diffSet R β α e
    · rw [indicator_of_mem hw]
      exact hle.trans (le_add_right le_rfl)
    by_cases hs : ∃ m ∈ s, y ∈ shadowDiff R (a m) (b m) e
    · obtain ⟨m, hm, hym⟩ := hs
      refine hle.trans (le_add_left ?_)
      have := Finset.single_le_sum
        (f := fun m => (shadowDiff R (a m) (b m) e).indicator F y) (fun _ _ => zero_le) hm
      simp only [indicator_of_mem hym] at this
      exact this
    · -- nothing changes at y
      have hiff : y + e ∈ wedge β α ↔ y ∈ wedge β α := by
        by_contra hh; exact hw ⟨hy, hh⟩
      have hAiff : y + e ∈ A ↔ y + 0 ∈ A := by
        rw [add_zero]
        rcases hA with rfl | rfl
        · exact hiff
        · exact not_congr hiff
      have hViff : y ∈ V₁ ↔ y ∈ V₀ := by
        rw [hV₁, hV₀]
        refine forall₂_congr fun m hm => not_congr ?_
        by_contra hh
        exact hs ⟨m, hm, hy, hh⟩
      have hdeq : dens f A e y = dens f A 0 y := by
        unfold dens
        by_cases hm : y + e ∈ A
        · rw [indicator_of_mem hm, indicator_of_mem (hAiff.mp hm)]
        · rw [indicator_of_notMem hm, indicator_of_notMem fun hh => hm (hAiff.mpr hh)]
      have hz : V₁.indicator (dens f A e) y = V₀.indicator (dens f A 0) y := by
        by_cases hv : y ∈ V₁
        · rw [indicator_of_mem hv, indicator_of_mem (hViff.mp hv), hdeq]
        · rw [indicator_of_notMem hv, indicator_of_notMem fun hh => hv (hViff.mpr hh)]
      rw [hz, sub_self, abs_zero, ENNReal.ofReal_zero]
      exact zero_le
  have hsm : ∀ m ∈ s, Measurable fun y => (shadowDiff R (a m) (b m) e).indicator F y :=
    fun m _ => hFm.indicator (measurableSet_shadowDiff _ _ _ _)
  refine (lintegral_mono hpt).trans ?_
  rw [lintegral_add_right _ (Finset.measurable_fun_sum s hsm), lintegral_finsetSum s hsm,
    ENNReal.ofReal_add (by positivity) (Finset.sum_nonneg hE), ENNReal.ofReal_sum_of_nonneg hE, hF]
  exact add_le_add (diff_lintegral_le h hR hL hα e)
    (Finset.sum_le_sum fun m hm => shadow_mass h hR e (hD m hm))

/-- One component of W as in the paper: only the part of the house visible from x counts. -/
def WcellO (f : ℝ → ℝ) (Ω c : Set ℂ) (x : ℂ) : ℝ :=
  ∫ y in c, f ‖y‖ * {z | z ∈ Ω ∧ Visible s p q x z}.indicator (fun _ => (1 : ℝ)) (x + y)

theorem WcellO_offset {f : ℝ → ℝ} {R : ℝ} {A Ω : Set ℂ} {x e : ℂ} {K : ℕ} {c : ℕ → Set ℂ}
    (hc : Grid R K c) (hΩ : WallsLonger Ω A x e R) {i : ℕ} (hi : i ∈ Finset.range K) (d : ℂ)
    (hd : ‖d‖ ≤ ‖e‖) (hf : ∀ m ∈ s, 0 < cross (p m - (x + d)) (q m - (x + d))) :
    WcellO s p q f Ω (c i) (x + d) = ∫ y in c i,
      (vis s (fun m => p m - (x + d)) (fun m => q m - (x + d))).indicator (dens f A d) y := by
  refine setIntegral_congr_fun (hc.meas i) fun y hy => ?_
  have hy' : ‖y‖ < R := by simpa using hc.sub hi hy
  have hiff := hΩ (y + d) (by linarith [norm_add_le y d])
  rw [show x + (y + d) = x + d + y by ring] at hiff
  have hv := visible_iff_vis s p q hf y
  by_cases h1 : y ∈ vis s (fun m => p m - (x + d)) (fun m => q m - (x + d))
  · rw [indicator_of_mem h1]
    unfold dens
    by_cases h2 : y + d ∈ A
    · rw [indicator_of_mem h2, indicator_of_mem
        (show x + d + y ∈ {z | z ∈ Ω ∧ Visible s p q (x + d) z} from ⟨hiff.mpr h2, hv.mpr h1⟩)]
    · rw [indicator_of_notMem h2, indicator_of_notMem
        (show x + d + y ∉ {z | z ∈ Ω ∧ Visible s p q (x + d) z} from fun hh => h2 (hiff.mp hh.1))]
  · rw [indicator_of_notMem h1, indicator_of_notMem
      (show x + d + y ∉ {z | z ∈ Ω ∧ Visible s p q (x + d) z} from fun hh => h1 (hv.mp hh.2)),
      mul_zero]

/-- Mệnh đề md:lech with obstacles, every grid: the wall term plus, for each obstacle edge, at most
2 R M (2 R |e|/|p - x| + 2 R |e|/|q - x| + |e · n|). The vertex moves by less than its distance to
the line of each edge; the ends of an edge are named so that cross (p - x) (q - x) > 0. -/
theorem vertex_offset_obstacles {f : ℝ → ℝ} {R M L β α σ : ℝ} {A Ω : Set ℂ} {x e : ℂ} {K : ℕ}
    {c : ℕ → Set ℂ} (h : Weight f R M L) (hR : 0 < R) (hL : 0 ≤ L) (hα : Corner β α σ)
    (hA : IsCorner A β α) (hΩ : WallsLonger Ω A x e R) (hc : Grid R K c)
    (hfar : ∀ m ∈ s, ‖e‖ * ‖q m - p m‖ < cross (p m - x) (q m - x)) :
    ∑ i ∈ Finset.range K, |WcellO s p q f Ω (c i) (x + e) - WcellO s p q f Ω (c i) x|
      ≤ ((|(fr β e).im| + |(fr (β + α) e).im|) * (∫ r in (0 : ℝ)..R, f r)
        + (M / σ + L * R) * (|(fr β e).im| + |(fr (β + α) e).im|) ^ 2)
        + ∑ m ∈ s, edgeTerm R M e (p m - x) (q m - x) := by
  have hpos : ∀ m ∈ s, 0 < cross (p m - x) (q m - x) ∧ 0 < cross (p m - x - e) (q m - x - e) := by
    intro m hm
    refine cross_shift_pos ?_
    rw [sub_sub_sub_cancel_right]
    exact hfar m hm
  have e1 : ∀ i ∈ Finset.range K, WcellO s p q f Ω (c i) (x + e) - WcellO s p q f Ω (c i) x
      = ∫ y in c i, ((vis s (fun m => p m - x - e) (fun m => q m - x - e)).indicator (dens f A e) y
        - (vis s (fun m => p m - x) (fun m => q m - x)).indicator (dens f A 0) y) := by
    intro i hi
    have t1 := WcellO_offset (f := f) s p q hc hΩ hi e le_rfl
      (fun m hm => by rw [← sub_sub, ← sub_sub]; exact (hpos m hm).2)
    have t0 := WcellO_offset (f := f) s p q hc hΩ hi 0 (by simp)
      (fun m hm => by rw [add_zero]; exact (hpos m hm).1)
    simp only [add_zero] at t0
    simp only [← sub_sub] at t1
    rw [t1, t0]
    exact (integral_sub
      ((Integrable.indicator (dens_integrableOn h hA.measurableSet e)
        (measurableSet_vis s _ _)).mono_measure (Measure.restrict_mono (hc.sub hi) le_rfl))
      ((Integrable.indicator (dens_integrableOn h hA.measurableSet 0)
        (measurableSet_vis s _ _)).mono_measure (Measure.restrict_mono (hc.sub hi) le_rfl))).symm
  rw [Finset.sum_congr rfl fun i hi => by rw [e1 i hi]]
  refine (hc.le_L1 ?_).trans (L1_obstacles s h hR hL hα hA e _ _ fun m hm => (hpos m hm).1)
  exact (Integrable.indicator (dens_integrableOn h hA.measurableSet e)
    (measurableSet_vis s _ _)).sub (Integrable.indicator
      (dens_integrableOn h hA.measurableSet 0) (measurableSet_vis s _ _))

end Obstacles

end Feature1Vertex

#print axioms Feature1Vertex.vertex_offset_upper
#print axioms Feature1Vertex.vertex_offset_ratio
#print axioms Feature1Vertex.vertex_offset_ratio_reflex
#print axioms Feature1Vertex.vertex_offset_ratio_one
#print axioms Feature1Vertex.vertex_offset_ratio_wall
#print axioms Feature1Vertex.vertex_offset_attained
#print axioms Feature1Vertex.vertex_offset_attained_ringSector
#print axioms Feature1Vertex.ringSector_eq
#print axioms Feature1Vertex.ringSector_grid
#print axioms Feature1Vertex.true_in_K_nearest
#print axioms Feature1Vertex.vertex_offset_K_nearest
#print axioms Feature1Vertex.visible_iff_polygon
#print axioms Feature1Vertex.vertex_offset_obstacles
