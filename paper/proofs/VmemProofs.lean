import Mathlib

/-! Algebraic supporting lemmas for the submitted Vmem-phi paper.
Not a complete formalization of the appendix. -/

open Finset

namespace VmemProofs

noncomputable def spike (θ v : ℝ) : ℝ := if θ ≤ v then 1 else 0

variable {T : ℕ}

def dev (lam W : ℝ) (Δ : ℕ → ℝ) (γ : ℝ) : ℕ → ℝ
  | 0 => W * (γ * Δ 0)
  | (n + 1) => lam * dev lam W Δ γ n + W * (γ * Δ (n + 1))

/-- Appendix A.3 Eq.20: scalar reset-free linear response. See README for scope limitations. -/
theorem dev_linear (lam W : ℝ) (Δ : ℕ → ℝ) (γ : ℝ) :
    ∀ n, dev lam W Δ γ n = γ * dev lam W Δ 1 n := by
  intro n
  induction n with
  | zero => simp only [dev]; ring
  | succ k ih => simp only [dev]; rw [ih]; ring

noncomputable def varV (lam W sX : ℝ) : ℝ := W ^ 2 * sX / (1 - lam ^ 2)

/-- Appendix A.3 Eq.21: scalar white-input covariance special case. See README for scope limitations. -/
theorem varV_lyapunov (lam W sX : ℝ) (h : lam ^ 2 ≠ 1) :
    varV lam W sX = lam ^ 2 * varV lam W sX + W ^ 2 * sX := by
  unfold varV
  field_simp
  ring

/-- Appendix A.3 Eq.21: scalar covariance-growth consequence. See README for scope limitations. -/
theorem varV_mono (lam W s0 sD : ℝ) (hlam : lam ^ 2 < 1) (hsD : 0 ≤ sD) :
    Monotone (fun γ => varV lam W (s0 + γ * sD)) := by
  have hden : (0 : ℝ) < 1 - lam ^ 2 := by linarith
  have hne : (1 - lam ^ 2) ≠ 0 := ne_of_gt hden
  intro a b hab
  simp only [varV]
  rw [← sub_nonneg]
  have heq : W ^ 2 * (s0 + b * sD) / (1 - lam ^ 2) - W ^ 2 * (s0 + a * sD) / (1 - lam ^ 2)
      = W ^ 2 * sD * (b - a) / (1 - lam ^ 2) := by field_simp; ring
  rw [heq]
  apply div_nonneg _ hden.le
  exact mul_nonneg (mul_nonneg (sq_nonneg W) hsD) (by linarith)

/-- Appendix A.3 Eq.24: conditional nonnegative-coefficient polynomial monotonicity. See README for scope limitations. -/
theorem score_mono (n c1 c2 : ℝ) (hc1 : 0 ≤ c1) (hc2 : 0 ≤ c2) :
    MonotoneOn (fun γ => n + c1 * γ + c2 * γ ^ 2) (Set.Ici 0) := by
  intro a ha b hb hab
  simp only [Set.mem_Ici] at ha hb
  nlinarith [mul_nonneg hc1 (sub_nonneg.mpr hab),
             mul_nonneg hc2 (mul_nonneg (sub_nonneg.mpr hab) (add_nonneg ha hb))]

noncomputable def spikeTrain (θ : ℝ) {T : ℕ} (V : Fin T → ℝ) : Fin T → ℝ := fun t => spike θ (V t)

/-- Appendix A.4 Eq.25: deterministic factorization premise only, not mutual-information DPI. See README for scope limitations. -/
theorem spike_factors_through_membrane {β : Type*} (θ : ℝ) {T : ℕ}
    (g : (Fin T → ℝ) → β) :
    ∃ f : (Fin T → ℝ) → β, ∀ V, g (spikeTrain θ V) = f V :=
  ⟨fun V => g (spikeTrain θ V), fun _ => rfl⟩

/-- Appendix A.3 Eq.20: scalar recurrence unrolling, shifted time indexing. See README for scope limitations. -/
theorem dev_closed_form (lam W : ℝ) (Δ : ℕ → ℝ) :
    ∀ n, dev lam W Δ 1 n = ∑ k ∈ Finset.range (n + 1), lam ^ (n - k) * (W * Δ k) := by
  intro n
  induction n with
  | zero => simp [dev]
  | succ m ih =>
    have hdev : dev lam W Δ 1 (m + 1) = lam * dev lam W Δ 1 m + W * Δ (m + 1) := by
      simp [dev]
    have hterm : ∀ k ∈ Finset.range (m + 1),
        lam * (lam ^ (m - k) * (W * Δ k)) = lam ^ (m + 1 - k) * (W * Δ k) := by
      intro k hk
      have hk' : k ≤ m := Nat.lt_succ_iff.mp (Finset.mem_range.mp hk)
      rw [← mul_assoc, ← pow_succ']
      congr 2
      omega
    rw [hdev, ih, Finset.mul_sum, Finset.sum_congr rfl hterm]
    conv_rhs => rw [Finset.sum_range_succ]
    simp

/-- Appendix A.3 Eq.21: scalar geometric-series identity. See README for scope limitations. -/
theorem varV_tsum (lam W sX : ℝ) (h0 : 0 ≤ lam ^ 2) (h1 : lam ^ 2 < 1) :
    (∑' k : ℕ, (lam ^ 2) ^ k) * (W ^ 2 * sX) = varV lam W sX := by
  unfold varV
  rw [tsum_geometric_of_lt_one h0 h1, inv_mul_eq_div]

/-- Appendix A.3 Eq.24: PSD quadratic coefficient nonnegativity. See README for scope limitations. -/
open Matrix in
theorem score_quadCoeff_nonneg {m : ℕ} (P : Matrix (Fin m) (Fin m) ℝ)
    (hP : P.PosSemidef) (b : Fin m → ℝ) : 0 ≤ b ⬝ᵥ (P *ᵥ b) := by
  have h := hP.dotProduct_mulVec_nonneg b
  simpa using h

/-- Appendix A.3 Eq.24: conditional PSD polynomial monotonicity. See README for scope limitations. -/
open Matrix in
theorem score_mono_of_posSemidef {m : ℕ} (nconst c1 : ℝ) (hc1 : 0 ≤ c1)
    (P : Matrix (Fin m) (Fin m) ℝ) (hP : P.PosSemidef) (b : Fin m → ℝ) :
    MonotoneOn (fun γ => nconst + c1 * γ + (b ⬝ᵥ (P *ᵥ b)) * γ ^ 2) (Set.Ici 0) :=
  score_mono nconst c1 _ hc1 (score_quadCoeff_nonneg P hP b)

section SpatialPooling
variable {T : Type*} [Fintype T]

noncomputable def mean (v : T → ℝ) : ℝ := (∑ t, v t) / Fintype.card T

/-- Appendix A.4 Eq.26: spatial permutations preserve GAP. -/
theorem mean_permutation (e : T ≃ T) (v : T → ℝ) :
    mean (fun t => v (e t)) = mean v := by
  unfold mean
  rw [Equiv.sum_comp e]

end SpatialPooling

/-- Appendix A.4 Eq.26: a statistic of an invariant pooled value is invariant. -/
theorem downstream_invariant {A B C : Type*} (P : A → A) (R : A → B)
    (g : B → C) (h : ∀ x, R (P x) = R x) (x : A) :
    g (R (P x)) = g (R x) := by rw [h]

end VmemProofs
