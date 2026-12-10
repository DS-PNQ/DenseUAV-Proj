/-
Feature 1+ model: machine-checked statements for the mathematical model of W+ in
cuoi_ky_3file/bao_cao_cuoi_ky.tex, section "Mô hình toán của W+" (sec:wplustoan), and the corollary and
remarks after the voting theorem. Companion of D:\feature1\lean\Feature1Plus.lean (that file is not
modified; the voting theorem itself, vote_mode_near_truth, is proved there).

Checked with Lean 4.36.0 + Mathlib v4.36.0 (commit fc4f59e5, project "mathlib-stable" on
live.lean-lang.org), 2026-12-09: 20 theorems, no errors, no warnings, axioms only propext,
Classical.choice, Quot.sound.

A. Rotation equivariance (Bổ đề bd:quay), (column, row) pixel coordinates as in the notebooks
     rot_e                  Rot_ψ e_θ = e_{θ-ψ},  e_θ = (cos θ, -sin θ)
     pose_add_rot           T(q + r e_θ) = T(q) + r e_{θ-ψ}
     pose_mem_iff           q + r e_θ ∈ T⁻¹(Ω)  ↔  T(q) + r e_{θ-ψ} ∈ Ω
     W_rotate               W_{k,j}(q; T⁻¹Ω) = W_{k,j-s}(T q; Ω)  when ψ = s Δθ
     W_periodic             W_{k,j+Nθ} = W_{k,j}: the sector index lives in Z/Nθ, so W(q) = roll_s W(v)
B. Error of a true vote (Mệnh đề md:phieudung); positions in ℂ, Rot_ψ x = e^{iψ} x
     norm_exp_sub_exp       ‖e^{ia} - e^{ib}‖ = 2 |sin((a - b)/2)|
     true_vote_error        ‖C_ij - C*‖ ≤ ‖e_i‖ + 2 |sin((ψ_ij - ψ*)/2)| ‖q̄_i - c‖
     true_vote_error_known  heading known: ‖C_ij - C*‖ = ‖e_i‖
C. Score with tie-break (pose space)
     score_tiebreak         n(u) > n(w), penalties in [0, 1/2]  ⟹  σ(u) > σ(w)
     pose_dist_eq           Mathlib's distance on a product is the max, as D in (eq:Dtuthe)
D. Cluster mean (Nhận xét nx:ho (i))
     mean_mem_closedBall    the mean of points within ρ of a is within ρ of a (any normed space)
     cluster_mean_near_truth  winner within 3r of the truth, members within 2r of the winner
                            ⟹  the reported mean is within 5r
E. Dense certificate (Hệ quả hq:margin)
     dense_certificate      Δ > 2ε  ⟹  no pose scoring ≤ ε is far from the truth
     dense_argmin_near      in particular the global minimiser (method dense) is not far

NOT formalized: Prop. md:lech (vertex offset), the sampling of W by the midpoint rule, and every
experimental number.
-/
import Mathlib

open MeasureTheory
open scoped ENNReal

set_option linter.unusedSectionVars false

noncomputable section

namespace Feature1PlusModel

/-! ## A. Rotation equivariance -/

/-- Rot_ψ on (column, row) offsets, as the function rot in the notebooks. -/
def rot (ψ : ℝ) (p : ℝ × ℝ) : ℝ × ℝ :=
  (Real.cos ψ * p.1 - Real.sin ψ * p.2, Real.sin ψ * p.1 + Real.cos ψ * p.2)

/-- Direction of angle θ in (column, row) coordinates: θ counter-clockwise with y up, rows down. -/
def e (θ : ℝ) : ℝ × ℝ := (Real.cos θ, -Real.sin θ)

/-- The pose map T_{C,ψ}(p) = C + Rot_ψ (p - c): image pixel p sees map point T_{C,ψ}(p). -/
def pose (C c : ℝ × ℝ) (ψ : ℝ) (p : ℝ × ℝ) : ℝ × ℝ := C + rot ψ (p - c)

/-- Sector width Δθ = 2π / Nθ. -/
def dθ (Nt : ℕ) : ℝ := 2 * Real.pi / Nt

/-- W_{k,j}(x; A) of equation (eq:wkj): ring k, sector j (integer indices), radial weight f. -/
def W (f : ℝ → ℝ) (R : ℝ) (Nr Nt : ℕ) (A : Set (ℝ × ℝ)) (x : ℝ × ℝ) (k j : ℤ) : ℝ :=
  ∫ r in ((k - 1 : ℝ) * R / Nr)..((k : ℝ) * R / Nr),
    ∫ θ in ((j - 1 : ℝ) * dθ Nt)..((j : ℝ) * dθ Nt),
      f r * A.indicator (fun _ => (1 : ℝ)) (x + r • e θ) * r

theorem rot_e (ψ θ : ℝ) : rot ψ (e θ) = e (θ - ψ) := by
  ext <;> simp only [rot, e, Real.cos_sub, Real.sin_sub] <;> ring

theorem rot_add (ψ : ℝ) (p q : ℝ × ℝ) : rot ψ (p + q) = rot ψ p + rot ψ q := by
  ext <;> simp only [rot, Prod.fst_add, Prod.snd_add] <;> ring

theorem rot_smul (ψ r : ℝ) (p : ℝ × ℝ) : rot ψ (r • p) = r • rot ψ p := by
  ext <;> simp only [rot, Prod.smul_fst, Prod.smul_snd, smul_eq_mul] <;> ring

theorem pose_add_rot (C c q : ℝ × ℝ) (ψ r θ : ℝ) :
    pose C c ψ (q + r • e θ) = pose C c ψ q + r • e (θ - ψ) := by
  unfold pose
  rw [show q + r • e θ - c = (q - c) + r • e θ by abel, rot_add, rot_smul, rot_e]
  abel

theorem pose_mem_iff (Ω : Set (ℝ × ℝ)) (C c q : ℝ × ℝ) (ψ r θ : ℝ) :
    q + r • e θ ∈ pose C c ψ ⁻¹' Ω ↔ pose C c ψ q + r • e (θ - ψ) ∈ Ω := by
  rw [Set.mem_preimage, pose_add_rot]

/-- Rotation equivariance (Bổ đề bd:quay). If the mask is the map seen from pose (C, ψ) with
ψ = s Δθ, the vector at an image vertex q equals the vector at the map vertex v = T(q) with every
sector index moved by s: a_i = roll_s b_{π(i)}. -/
theorem W_rotate (f : ℝ → ℝ) (R : ℝ) (Nr Nt : ℕ) (Ω : Set (ℝ × ℝ)) (C c q : ℝ × ℝ) (ψ : ℝ)
    (s k j : ℤ) (hψ : ψ = s * dθ Nt) :
    W f R Nr Nt (pose C c ψ ⁻¹' Ω) q k j = W f R Nr Nt Ω (pose C c ψ q) k (j - s) := by
  have inner : ∀ r : ℝ,
      (∫ θ in ((j - 1 : ℝ) * dθ Nt)..((j : ℝ) * dθ Nt),
        f r * (pose C c ψ ⁻¹' Ω).indicator (fun _ => (1 : ℝ)) (q + r • e θ) * r)
      = ∫ θ in ((((j - s : ℤ) : ℝ) - 1) * dθ Nt)..(((j - s : ℤ) : ℝ) * dθ Nt),
        f r * Ω.indicator (fun _ => (1 : ℝ)) (pose C c ψ q + r • e θ) * r := by
    intro r
    have h : ∀ θ, f r * (pose C c ψ ⁻¹' Ω).indicator (fun _ => (1 : ℝ)) (q + r • e θ) * r
        = f r * Ω.indicator (fun _ => (1 : ℝ)) (pose C c ψ q + r • e (θ - ψ)) * r := by
      intro θ
      classical
      simp only [Set.indicator_apply, pose_mem_iff]
    simp_rw [h]
    rw [intervalIntegral.integral_comp_sub_right
      (fun θ => f r * Ω.indicator (fun _ => (1 : ℝ)) (pose C c ψ q + r • e θ) * r) ψ]
    have e1 : ((j : ℝ) - 1) * dθ Nt - ψ = (((j - s : ℤ) : ℝ) - 1) * dθ Nt := by
      rw [hψ]; push_cast; ring
    have e2 : (j : ℝ) * dθ Nt - ψ = ((j - s : ℤ) : ℝ) * dθ Nt := by
      rw [hψ]; push_cast; ring
    rw [e1, e2]
  unfold W
  exact intervalIntegral.integral_congr fun r _ => inner r

theorem e_add_two_pi (θ : ℝ) : e (θ + 2 * Real.pi) = e θ := by
  simp only [e, Real.cos_add_two_pi, Real.sin_add_two_pi]

/-- Sector indices are taken modulo Nθ: W_{k,j+Nθ} = W_{k,j}. -/
theorem W_periodic (f : ℝ → ℝ) (R : ℝ) (Nr Nt : ℕ) (hN : Nt ≠ 0) (A : Set (ℝ × ℝ))
    (x : ℝ × ℝ) (k j : ℤ) : W f R Nr Nt A x k (j + Nt) = W f R Nr Nt A x k j := by
  have hNt : (Nt : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hN
  have hturn : (Nt : ℝ) * dθ Nt = 2 * Real.pi := by
    unfold dθ
    rw [mul_div_assoc']
    exact mul_div_cancel_left₀ _ hNt
  have inner : ∀ r : ℝ,
      (∫ θ in ((((j + Nt : ℤ) : ℝ) - 1) * dθ Nt)..(((j + Nt : ℤ) : ℝ) * dθ Nt),
        f r * A.indicator (fun _ => (1 : ℝ)) (x + r • e θ) * r)
      = ∫ θ in ((j - 1 : ℝ) * dθ Nt)..((j : ℝ) * dθ Nt),
        f r * A.indicator (fun _ => (1 : ℝ)) (x + r • e θ) * r := by
    intro r
    have e1 : (((j + Nt : ℤ) : ℝ) - 1) * dθ Nt = ((j : ℝ) - 1) * dθ Nt + 2 * Real.pi := by
      rw [← hturn]; push_cast; ring
    have e2 : ((j + Nt : ℤ) : ℝ) * dθ Nt = (j : ℝ) * dθ Nt + 2 * Real.pi := by
      rw [← hturn]; push_cast; ring
    rw [e1, e2, ← intervalIntegral.integral_comp_add_right
      (fun θ => f r * A.indicator (fun _ => (1 : ℝ)) (x + r • e θ) * r) (2 * Real.pi)]
    simp only [e_add_two_pi]
  unfold W
  exact intervalIntegral.integral_congr fun r _ => inner r

/-! ## B. Error of a true vote -/

theorem norm_exp_sub_exp (a b : ℝ) :
    ‖Complex.exp (a * Complex.I) - Complex.exp (b * Complex.I)‖ = 2 * |Real.sin ((a - b) / 2)| := by
  have h1 : Real.cos (a - b) = 1 - 2 * Real.sin ((a - b) / 2) ^ 2 := by
    have h2 := Real.cos_two_mul ((a - b) / 2)
    have h3 := Real.sin_sq_add_cos_sq ((a - b) / 2)
    rw [show 2 * ((a - b) / 2) = a - b by ring] at h2
    linarith
  have h4 := Real.cos_sub a b
  have key : ‖Complex.exp (a * Complex.I) - Complex.exp (b * Complex.I)‖ ^ 2
      = (2 * |Real.sin ((a - b) / 2)|) ^ 2 := by
    rw [← Complex.normSq_eq_norm_sq, Complex.normSq_apply]
    simp only [Complex.sub_re, Complex.sub_im, Complex.exp_ofReal_mul_I_re,
      Complex.exp_ofReal_mul_I_im]
    rw [mul_pow, sq_abs]
    linear_combination (Real.sin_sq_add_cos_sq a) + (Real.sin_sq_add_cos_sq b) + 2 * h4 - 2 * h1
  have hx := norm_nonneg (Complex.exp (a * Complex.I) - Complex.exp (b * Complex.I))
  have hy : 0 ≤ 2 * |Real.sin ((a - b) / 2)| := by positivity
  nlinarith [key, hx, hy]

/-- Error of a true vote (Mệnh đề md:phieudung). The wall corner sits at qbar in the image, the
network puts the vertex at qbar + err, the map vertex is v = C* + Rot_{ψ*}(qbar - c), and the vote
is C = v - Rot_ψ (qbar + err - c). -/
theorem true_vote_error (Cs c qbar err v : ℂ) (ψs ψ : ℝ)
    (hv : v = Cs + Complex.exp (ψs * Complex.I) * (qbar - c)) :
    ‖(v - Complex.exp (ψ * Complex.I) * (qbar + err - c)) - Cs‖
      ≤ ‖err‖ + 2 * |Real.sin ((ψ - ψs) / 2)| * ‖qbar - c‖ := by
  have h : (v - Complex.exp (ψ * Complex.I) * (qbar + err - c)) - Cs
      = (Complex.exp (ψs * Complex.I) - Complex.exp (ψ * Complex.I)) * (qbar - c)
        - Complex.exp (ψ * Complex.I) * err := by
    rw [hv]; ring
  rw [h]
  calc _ ≤ ‖(Complex.exp (ψs * Complex.I) - Complex.exp (ψ * Complex.I)) * (qbar - c)‖
          + ‖Complex.exp (ψ * Complex.I) * err‖ := norm_sub_le _ _
    _ = 2 * |Real.sin ((ψs - ψ) / 2)| * ‖qbar - c‖ + ‖err‖ := by
          rw [norm_mul, norm_mul, norm_exp_sub_exp, Complex.norm_exp_ofReal_mul_I, one_mul]
    _ = ‖err‖ + 2 * |Real.sin ((ψ - ψs) / 2)| * ‖qbar - c‖ := by
          rw [show (ψs - ψ) / 2 = -((ψ - ψs) / 2) by ring, Real.sin_neg, abs_neg]
          ring

/-- With the heading known, a true vote is off by exactly the vertex placement error. -/
theorem true_vote_error_known (Cs c qbar err v : ℂ) (ψ : ℝ)
    (hv : v = Cs + Complex.exp (ψ * Complex.I) * (qbar - c)) :
    ‖(v - Complex.exp (ψ * Complex.I) * (qbar + err - c)) - Cs‖ = ‖err‖ := by
  rw [show (v - Complex.exp (ψ * Complex.I) * (qbar + err - c)) - Cs
      = -(Complex.exp (ψ * Complex.I) * err) by rw [hv]; ring,
    norm_neg, norm_mul, Complex.norm_exp_ofReal_mul_I, one_mul]

/-! ## C. Score with tie-break -/

/-- σ = n - (1/2) d / d_max: the penalty lies in [0, 1/2], so it only breaks ties and the vote with
the largest σ also has the largest neighbour count n, as vote_mode_near_truth requires. -/
theorem score_tiebreak (nu nw : ℕ) (pu pw : ℝ) (hn : nw < nu) (hu : pu ≤ 1 / 2) (hw : 0 ≤ pw) :
    (nw : ℝ) - pw < (nu : ℝ) - pu := by
  have h1 : nw + 1 ≤ nu := hn
  have h2 : (nw : ℝ) + 1 ≤ nu := by exact_mod_cast h1
  linarith

/-- The pose distance D of (eq:Dtuthe) is a max of two distances, which is Mathlib's distance on a
product: vote_mode_near_truth (Feature1Plus.lean) applies to (position, scaled heading) as is. -/
theorem pose_dist_eq {E F : Type*} [PseudoMetricSpace E] [PseudoMetricSpace F] (x y : E × F) :
    dist x y = max (dist x.1 y.1) (dist x.2 y.2) := Prod.dist_eq

/-! ## D. Cluster mean -/

theorem mean_mem_closedBall {E : Type*} [SeminormedAddCommGroup E] [NormedSpace ℝ E] {ι : Type*}
    (s : Finset ι) (hs : s.Nonempty) (x : ι → E) (a : E) (ρ : ℝ) (h : ∀ i ∈ s, ‖x i - a‖ ≤ ρ) :
    ‖(s.card : ℝ)⁻¹ • ∑ i ∈ s, x i - a‖ ≤ ρ := by
  have hc : (0 : ℝ) < s.card := by exact_mod_cast hs.card_pos
  have hsum : (s.card : ℝ)⁻¹ • ∑ i ∈ s, x i - a = (s.card : ℝ)⁻¹ • ∑ i ∈ s, (x i - a) := by
    rw [Finset.sum_sub_distrib, smul_sub, Finset.sum_const, ← Nat.cast_smul_eq_nsmul ℝ, smul_smul,
      inv_mul_cancel₀ hc.ne', one_smul]
  have hb : ‖∑ i ∈ s, (x i - a)‖ ≤ s.card * ρ :=
    calc ‖∑ i ∈ s, (x i - a)‖ ≤ ∑ i ∈ s, ‖x i - a‖ := norm_sum_le _ _
      _ ≤ ∑ _i ∈ s, ρ := Finset.sum_le_sum h
      _ = s.card * ρ := by rw [Finset.sum_const, nsmul_eq_mul]
  rw [hsum, norm_smul, Real.norm_eq_abs, abs_inv, abs_of_pos hc]
  calc (s.card : ℝ)⁻¹ * ‖∑ i ∈ s, (x i - a)‖ ≤ (s.card : ℝ)⁻¹ * (s.card * ρ) :=
        mul_le_mul_of_nonneg_left hb (inv_nonneg.mpr hc.le)
    _ = ρ := by rw [← mul_assoc, inv_mul_cancel₀ hc.ne', one_mul]

/-- Nhận xét nx:ho (i): the code reports the mean of the winning cluster, not the winning vote.
With the winner within 3r of the truth and every member within 2r of the winner, the mean is
within 5r (7.5 m for r = 1.5 m), which is above the 5 m success threshold. -/
theorem cluster_mean_near_truth {E : Type*} [SeminormedAddCommGroup E] [NormedSpace ℝ E]
    {ι : Type*} (s : Finset ι) (hs : s.Nonempty) (x : ι → E) (cw cs : E) (r : ℝ)
    (hw : ‖cw - cs‖ ≤ 3 * r) (h : ∀ i ∈ s, ‖x i - cw‖ ≤ 2 * r) :
    ‖(s.card : ℝ)⁻¹ • ∑ i ∈ s, x i - cs‖ ≤ 5 * r := by
  have hm := mean_mem_closedBall s hs x cw (2 * r) h
  calc ‖(s.card : ℝ)⁻¹ • ∑ i ∈ s, x i - cs‖
      = ‖((s.card : ℝ)⁻¹ • ∑ i ∈ s, x i - cw) + (cw - cs)‖ := by congr 1; abel
    _ ≤ ‖(s.card : ℝ)⁻¹ • ∑ i ∈ s, x i - cw‖ + ‖cw - cs‖ := norm_add_le _ _
    _ ≤ 2 * r + 3 * r := add_le_add hm hw
    _ = 5 * r := by ring

theorem five_r_code : 5 * (3 / 2 : ℝ) = 15 / 2 := by norm_num

/-! ## E. Dense certificate -/

section Dense
variable {α : Type*} [MeasurableSpace α]

theorem symmDiff_subset_union' (A B C : Set α) :
    symmDiff A C ⊆ symmDiff A B ∪ symmDiff B C := by
  intro x hx
  simp only [Set.mem_symmDiff, Set.mem_union] at hx ⊢
  tauto

theorem measure_symmDiff_triangle' (μ : Measure α) (A B C : Set α) :
    μ (symmDiff A C) ≤ μ (symmDiff A B) + μ (symmDiff B C) :=
  (measure_mono (symmDiff_subset_union' A B C)).trans (measure_union_le _ _)

/-- Hệ quả hq:margin. G t is the map seen from pose t, Gs the map seen from the true pose, far t
says that t is more than 5 m from the truth. If the segmentation error is at most ε and every far
pose changes the map by at least Δ > 2ε, then no pose scoring at most ε is far. -/
theorem dense_certificate (μ : Measure α) {T : Type*} (G : T → Set α) (far : T → Prop)
    (P Gs : Set α) {ε Δ : ℝ≥0∞} (hseg : μ (symmDiff P Gs) ≤ ε)
    (hsep : ∀ t, far t → Δ ≤ μ (symmDiff Gs (G t))) (hgap : 2 * ε < Δ)
    (t : T) (ht : μ (symmDiff P (G t)) ≤ ε) : ¬ far t := by
  intro hf
  have h2 : μ (symmDiff Gs P) ≤ ε := by rw [symmDiff_comm]; exact hseg
  have h3 : Δ ≤ ε + ε :=
    (hsep t hf).trans ((measure_symmDiff_triangle' μ Gs P (G t)).trans (add_le_add h2 ht))
  have h4 : Δ ≤ 2 * ε := by rw [two_mul]; exact h3
  exact absurd hgap (not_lt.mpr h4)

/-- The global minimiser of the dense score (method dense) is not far from the truth. -/
theorem dense_argmin_near (μ : Measure α) {T : Type*} (G : T → Set α) (far : T → Prop)
    (P Gs : Set α) (tstar : T) (hstar : G tstar = Gs) {ε Δ : ℝ≥0∞}
    (hseg : μ (symmDiff P Gs) ≤ ε) (hsep : ∀ t, far t → Δ ≤ μ (symmDiff Gs (G t)))
    (hgap : 2 * ε < Δ) (tmin : T)
    (hmin : ∀ t, μ (symmDiff P (G tmin)) ≤ μ (symmDiff P (G t))) : ¬ far tmin :=
  dense_certificate μ G far P Gs hseg hsep hgap tmin
    ((hmin tstar).trans (by rw [hstar]; exact hseg))

end Dense

end Feature1PlusModel

#print axioms Feature1PlusModel.W_rotate
#print axioms Feature1PlusModel.W_periodic
#print axioms Feature1PlusModel.true_vote_error
#print axioms Feature1PlusModel.true_vote_error_known
#print axioms Feature1PlusModel.score_tiebreak
#print axioms Feature1PlusModel.cluster_mean_near_truth
#print axioms Feature1PlusModel.dense_certificate
#print axioms Feature1PlusModel.dense_argmin_near
