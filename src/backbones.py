"""Bipartite projection filtering and statistical network backbone extraction."""

from dataclasses import dataclass

import networkx as nx
import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import optimize, special, stats

import src.graph_construction as gc


@dataclass(frozen=True)
class _DisparityEdge:
	"""Precomputed disparity filter metadata for a single undirected edge."""

	u: int
	v: int
	weight: float
	alpha_min: float
	attrs: dict[str, object]


def _build_count_matrix(
	enes_df: pd.DataFrame,
	caes_col: str,
	ciuo_col: str,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.int64]]:
	"""Build sorted integer CAES-by-CIUO count matrix directly from microdata."""
	valid_df: pd.DataFrame = enes_df[[caes_col, ciuo_col]].dropna()
	if valid_df.empty:
		empty_int: npt.NDArray[np.int64] = np.empty(0, dtype=np.int64)
		return np.empty((0, 0), dtype=np.int64), empty_int, empty_int

	caes_vals: npt.NDArray[np.int64] = valid_df[caes_col].to_numpy(dtype=np.int64)
	ciuo_vals: npt.NDArray[np.int64] = valid_df[ciuo_col].to_numpy(dtype=np.int64)

	row_ids: npt.NDArray[np.int64]
	row_inv: npt.NDArray[np.int64]
	row_ids, row_inv = np.unique(caes_vals, return_inverse=True)

	col_ids: npt.NDArray[np.int64]
	col_inv: npt.NDArray[np.int64]
	col_ids, col_inv = np.unique(ciuo_vals, return_inverse=True)

	n_rows: int = len(row_ids)
	n_cols: int = len(col_ids)
	flat_idx: npt.NDArray[np.int64] = row_inv * n_cols + col_inv
	counts_flat: npt.NDArray[np.int64] = np.bincount(flat_idx, minlength=n_rows * n_cols)
	matrix: npt.NDArray[np.int64] = counts_flat.reshape(n_rows, n_cols)
	return matrix, row_ids, col_ids


def build_filtered_hidalgo_projection(
	enes_df: pd.DataFrame,
	caes_col: str,
	ciuo_col: str,
	min_cell_weight: int = 1,
	min_occ_n: int = 1,
) -> nx.Graph:
	"""Build a vectorized weighted Hidalgo proximity projection with support filtering."""
	if caes_col not in enes_df.columns or ciuo_col not in enes_df.columns:
		raise KeyError(f"Columns '{caes_col}' and '{ciuo_col}' must exist in enes_df.")

	count_matrix: npt.NDArray[np.int64]
	occ_ids: npt.NDArray[np.int64]
	count_matrix, _, occ_ids = _build_count_matrix(enes_df, caes_col, ciuo_col)
	if count_matrix.size == 0:
		return nx.Graph()

	raw_col_sums: npt.NDArray[np.int64] = count_matrix.sum(axis=0)
	occ_mask: npt.NDArray[np.bool_] = raw_col_sums >= min_occ_n
	if not np.any(occ_mask):
		return nx.Graph()

	filtered_matrix: npt.NDArray[np.int64] = count_matrix[:, occ_mask].copy()
	active_occ_ids: npt.NDArray[np.int64] = occ_ids[occ_mask]

	if min_cell_weight > 1:
		filtered_matrix[filtered_matrix < min_cell_weight] = 0

	post_col_sums: npt.NDArray[np.int64] = filtered_matrix.sum(axis=0)
	positive_mask: npt.NDArray[np.bool_] = post_col_sums > 0
	if not np.any(positive_mask):
		return nx.Graph()

	w_float: npt.NDArray[np.float64] = filtered_matrix[:, positive_mask].astype(np.float64)
	final_occ_ids: npt.NDArray[np.int64] = active_occ_ids[positive_mask]

	dot_matrix: npt.NDArray[np.float64] = w_float.T @ w_float
	sq_norms: npt.NDArray[np.float64] = (w_float**2).sum(axis=0)

	graph: nx.Graph = nx.Graph()
	node_list: list[int] = [int(occ_id) for occ_id in final_occ_ids]
	graph.add_nodes_from(node_list)

	n_occ: int = len(node_list)
	if n_occ >= 2:
		triu_u: npt.NDArray[np.intp]
		triu_v: npt.NDArray[np.intp]
		triu_u, triu_v = np.triu_indices(n_occ, k=1)
		dot_vals: npt.NDArray[np.float64] = dot_matrix[triu_u, triu_v]
		pos_edge_mask: npt.NDArray[np.bool_] = dot_vals > 0.0
		if np.any(pos_edge_mask):
			u_pos: npt.NDArray[np.intp] = triu_u[pos_edge_mask]
			v_pos: npt.NDArray[np.intp] = triu_v[pos_edge_mask]
			denom: npt.NDArray[np.float64] = np.maximum(sq_norms[u_pos], sq_norms[v_pos])
			phi_vals: npt.NDArray[np.float64] = dot_vals[pos_edge_mask] / denom
			edges: list[tuple[int, int, float]] = [
				(node_list[int(u_idx)], node_list[int(v_idx)], float(phi))
				for u_idx, v_idx, phi in zip(u_pos, v_pos, phi_vals, strict=True)
			]
			graph.add_weighted_edges_from(edges)

	return gc.graph_sort_nodes_by_id(graph)


def compute_rca_biadjacency(biadj_df: pd.DataFrame, threshold: float = 1.0) -> pd.DataFrame:
	"""Compute binary Revealed Comparative Advantage (location quotient >= threshold)."""
	weights: npt.NDArray[np.float64] = biadj_df.to_numpy(dtype=np.float64)
	total: float = float(weights.sum())
	if total <= 0.0 or weights.size == 0:
		zeros: npt.NDArray[np.int64] = np.zeros(weights.shape, dtype=np.int64)
		return pd.DataFrame(zeros, index=biadj_df.index, columns=biadj_df.columns)

	row_sums: npt.NDArray[np.float64] = weights.sum(axis=1, keepdims=True)
	col_sums: npt.NDArray[np.float64] = weights.sum(axis=0, keepdims=True)

	row_shares: npt.NDArray[np.float64] = np.divide(
		weights,
		row_sums,
		out=np.zeros_like(weights, dtype=np.float64),
		where=row_sums > 0.0,
	)
	col_props: npt.NDArray[np.float64] = col_sums / total
	rca: npt.NDArray[np.float64] = np.divide(
		row_shares,
		col_props,
		out=np.zeros_like(weights, dtype=np.float64),
		where=col_props > 0.0,
	)
	binary: npt.NDArray[np.int64] = (rca >= threshold).astype(int)
	return pd.DataFrame(binary, index=biadj_df.index, columns=biadj_df.columns)


class DisparityBackbone:
	"""Serrano et al. (2009) disparity filter backbone extractor for weighted graphs."""

	def __init__(self, graph: nx.Graph) -> None:
		"""Precompute degrees, strengths, normalized weights, and disparity p-values."""
		self._graph: nx.Graph = gc.graph_sort_nodes_by_id(graph)
		degrees: dict[int, int] = dict(self._graph.degree())
		strengths: dict[int, float] = {
			int(node): float(
				sum(float(d.get("weight", 1.0)) for _, _, d in self._graph.edges(node, data=True))
			)
			for node in self._graph.nodes
		}

		edges_cache: list[_DisparityEdge] = []
		for u_raw, v_raw, data in self._graph.edges(data=True):
			u: int = int(u_raw)
			v: int = int(v_raw)
			weight: float = float(data.get("weight", 1.0))
			alpha_uv: float = self._endpoint_alpha(weight, degrees[u], strengths[u])
			alpha_vu: float = self._endpoint_alpha(weight, degrees[v], strengths[v])
			edge_attrs: dict[str, object] = dict(data)
			edge_attrs["weight"] = weight
			edges_cache.append(
				_DisparityEdge(
					u=u,
					v=v,
					weight=weight,
					alpha_min=min(alpha_uv, alpha_vu),
					attrs=edge_attrs,
				)
			)
		self._edges: list[_DisparityEdge] = edges_cache

	@staticmethod
	def _endpoint_alpha(weight: float, degree: int, strength: float) -> float:
		"""Compute one-sided Serrano disparity p-value alpha_ij = (1 - p_ij)^(k_i - 1)."""
		if degree <= 1 or strength <= 0.0:
			return 1.0
		p_ij: float = weight / strength
		complement: float = max(0.0, 1.0 - p_ij)
		return float(complement ** (degree - 1))

	def extract(self, alpha: float = 0.05) -> nx.Graph:
		"""Return canonical backbone graph retaining edges significant at level alpha."""
		backbone: nx.Graph = nx.Graph(**self._graph.graph)
		for node in sorted(self._graph.nodes):
			backbone.add_node(node, **self._graph.nodes[node])

		keep_all_unit: bool = alpha >= 1.0
		for edge in self._edges:
			if (keep_all_unit and edge.alpha_min <= 1.0) or (edge.alpha_min < alpha):
				backbone.add_edge(edge.u, edge.v, **edge.attrs)

		return gc.graph_sort_nodes_by_id(backbone)


class BiCMBackbone:
	"""Saracco et al. (2017) Bipartite Configuration Model (BiCM) backbone extractor."""

	def __init__(self, biadj_binary: pd.DataFrame) -> None:
		"""Store binary sector-by-occupation biadjacency matrix and occupation labels."""
		self._row_labels: list[int] = [int(idx) for idx in biadj_binary.index]
		self._col_labels: list[int] = [int(col) for col in biadj_binary.columns]
		self.biadj_: npt.NDArray[np.int64] = (biadj_binary.to_numpy(dtype=np.int64) > 0).astype(
			np.int64
		)
		self.prob_matrix_: npt.NDArray[np.float64] | None = None
		self.max_marginal_error_: float | None = None

	def fit(self, tol: float = 1e-9) -> "BiCMBackbone":
		"""Solve the maximum-entropy BiCM via iterative peeling and L-BFGS-B."""
		n_rows: int
		n_cols: int
		n_rows, n_cols = self.biadj_.shape
		prob_matrix: npt.NDArray[np.float64] = np.zeros((n_rows, n_cols), dtype=np.float64)

		if n_rows == 0 or n_cols == 0:
			self.prob_matrix_ = prob_matrix
			self.max_marginal_error_ = 0.0
			return self

		active_rows: npt.NDArray[np.bool_] = np.ones(n_rows, dtype=bool)
		active_cols: npt.NDArray[np.bool_] = np.ones(n_cols, dtype=bool)

		# Iteratively peel degenerate rows/cols (degree 0 or full) on the active submatrix
		changed: bool = True
		while changed and np.any(active_rows) and np.any(active_cols):
			changed = False
			sub_m: npt.NDArray[np.int64] = self.biadj_[np.ix_(active_rows, active_cols)]
			cur_n_rows: int = int(sub_m.shape[0])
			cur_n_cols: int = int(sub_m.shape[1])

			row_deg: npt.NDArray[np.int64] = sub_m.sum(axis=1)
			active_row_idx: npt.NDArray[np.intp] = np.flatnonzero(active_rows)
			zero_rows: npt.NDArray[np.intp] = active_row_idx[row_deg == 0]
			full_rows: npt.NDArray[np.intp] = active_row_idx[row_deg == cur_n_cols]

			if zero_rows.size > 0:
				prob_matrix[np.ix_(zero_rows, active_cols)] = 0.0
				active_rows[zero_rows] = False
				changed = True
			if full_rows.size > 0:
				prob_matrix[np.ix_(full_rows, active_cols)] = 1.0
				active_rows[full_rows] = False
				changed = True

			if not np.any(active_rows):
				break

			sub_m = self.biadj_[np.ix_(active_rows, active_cols)]
			cur_n_rows = int(sub_m.shape[0])
			col_deg: npt.NDArray[np.int64] = sub_m.sum(axis=0)
			active_col_idx: npt.NDArray[np.intp] = np.flatnonzero(active_cols)
			zero_cols: npt.NDArray[np.intp] = active_col_idx[col_deg == 0]
			full_cols: npt.NDArray[np.intp] = active_col_idx[col_deg == cur_n_rows]

			if zero_cols.size > 0:
				prob_matrix[np.ix_(active_rows, zero_cols)] = 0.0
				active_cols[zero_cols] = False
				changed = True
			if full_cols.size > 0:
				prob_matrix[np.ix_(active_rows, full_cols)] = 1.0
				active_cols[full_cols] = False
				changed = True

		if np.any(active_rows) and np.any(active_cols):
			sub_active: npt.NDArray[np.int64] = self.biadj_[np.ix_(active_rows, active_cols)]
			p_sub: npt.NDArray[np.float64] = self._solve_active_bicm(sub_active, tol=tol)
			prob_matrix[np.ix_(active_rows, active_cols)] = p_sub

		self.prob_matrix_ = prob_matrix
		obs_row_deg: npt.NDArray[np.float64] = self.biadj_.sum(axis=1).astype(np.float64)
		obs_col_deg: npt.NDArray[np.float64] = self.biadj_.sum(axis=0).astype(np.float64)
		exp_row_deg: npt.NDArray[np.float64] = prob_matrix.sum(axis=1)
		exp_col_deg: npt.NDArray[np.float64] = prob_matrix.sum(axis=0)

		row_err: float = float(np.max(np.abs(obs_row_deg - exp_row_deg)))
		col_err: float = float(np.max(np.abs(obs_col_deg - exp_col_deg)))
		self.max_marginal_error_ = max(row_err, col_err)
		return self

	@staticmethod
	def _solve_active_bicm(
		sub_matrix: npt.NDArray[np.int64],
		tol: float,
	) -> npt.NDArray[np.float64]:
		"""Minimize convex BiCM negative log-likelihood on non-degenerate submatrix."""
		n_r: int
		n_c: int
		n_r, n_c = sub_matrix.shape
		k_obs: npt.NDArray[np.float64] = sub_matrix.sum(axis=1).astype(np.float64)
		d_obs: npt.NDArray[np.float64] = sub_matrix.sum(axis=0).astype(np.float64)

		# Initialize near marginal logits with gauge theta[0] = 0.0
		row_p: npt.NDArray[np.float64] = np.clip(k_obs / n_c, 1e-4, 1.0 - 1e-4)
		col_p: npt.NDArray[np.float64] = np.clip(d_obs / n_r, 1e-4, 1.0 - 1e-4)
		theta_init: npt.NDArray[np.float64] = np.log(row_p / (1.0 - row_p))
		shift: float = float(theta_init[0])
		theta_free_init: npt.NDArray[np.float64] = theta_init[1:] - shift
		eta_init: npt.NDArray[np.float64] = np.log(col_p / (1.0 - col_p)) + shift
		x0: npt.NDArray[np.float64] = np.concatenate([theta_free_init, eta_init])

		def objective_and_grad(
			params: npt.NDArray[np.float64],
		) -> tuple[float, npt.NDArray[np.float64]]:
			theta: npt.NDArray[np.float64] = np.empty(n_r, dtype=np.float64)
			theta[0] = 0.0
			theta[1:] = params[: n_r - 1]
			eta: npt.NDArray[np.float64] = params[n_r - 1 :]

			z: npt.NDArray[np.float64] = theta[:, None] + eta[None, :]
			nll: float = float(
				np.sum(np.logaddexp(0.0, z)) - np.dot(k_obs, theta) - np.dot(d_obs, eta)
			)
			probs: npt.NDArray[np.float64] = special.expit(z)
			grad_theta: npt.NDArray[np.float64] = probs.sum(axis=1) - k_obs
			grad_eta: npt.NDArray[np.float64] = probs.sum(axis=0) - d_obs
			grad: npt.NDArray[np.float64] = np.concatenate([grad_theta[1:], grad_eta])
			return nll, grad

		gtol_target: float = min(tol * 0.1, 1e-11)
		result: optimize.OptimizeResult = optimize.minimize(
			objective_and_grad,
			x0,
			method="L-BFGS-B",
			jac=True,
			options={
				"ftol": 1e-15,
				"gtol": gtol_target,
				"maxiter": 10000,
				"maxcor": 20,
			},
		)

		theta_opt: npt.NDArray[np.float64] = np.empty(n_r, dtype=np.float64)
		theta_opt[0] = 0.0
		params: npt.NDArray[np.float64] = result.x.copy()
		theta_opt[1:] = params[: n_r - 1]
		eta_opt: npt.NDArray[np.float64] = params[n_r - 1 :]
		probs_opt: npt.NDArray[np.float64] = special.expit(theta_opt[:, None] + eta_opt[None, :])

		# Safeguarded damped Newton polish when L-BFGS-B stops on ftol before tol
		n_free: int = n_r - 1
		total_vars: int = n_free + n_c
		if total_vars <= 2500:
			for _ in range(10):
				grad_t: npt.NDArray[np.float64] = probs_opt.sum(axis=1)[1:] - k_obs[1:]
				grad_e: npt.NDArray[np.float64] = probs_opt.sum(axis=0) - d_obs
				grad_vec: npt.NDArray[np.float64] = np.concatenate([grad_t, grad_e])
				cur_err: float = float(np.max(np.abs(grad_vec)))
				if cur_err <= tol:
					break

				var_mat: npt.NDArray[np.float64] = probs_opt * (1.0 - probs_opt)
				var_t: npt.NDArray[np.float64] = var_mat[1:, :]
				hessian: npt.NDArray[np.float64] = np.zeros(
					(total_vars, total_vars),
					dtype=np.float64,
				)
				idx_t: npt.NDArray[np.intp] = np.arange(n_free)
				idx_e: npt.NDArray[np.intp] = n_free + np.arange(n_c)
				hessian[idx_t, idx_t] = var_t.sum(axis=1) + 1e-12
				hessian[idx_e, idx_e] = var_mat.sum(axis=0) + 1e-12
				hessian[:n_free, n_free:] = var_t
				hessian[n_free:, :n_free] = var_t.T

				try:
					step: npt.NDArray[np.float64] = np.linalg.solve(hessian, grad_vec)
				except np.linalg.LinAlgError:
					break

				alpha_step: float = 1.0
				accepted: bool = False
				for _ in range(6):
					cand_params: npt.NDArray[np.float64] = params - alpha_step * step
					cand_theta: npt.NDArray[np.float64] = np.empty(n_r, dtype=np.float64)
					cand_theta[0] = 0.0
					cand_theta[1:] = cand_params[:n_free]
					cand_eta: npt.NDArray[np.float64] = cand_params[n_free:]
					cand_probs: npt.NDArray[np.float64] = special.expit(
						cand_theta[:, None] + cand_eta[None, :]
					)
					cand_err: float = max(
						float(np.max(np.abs(cand_probs.sum(axis=1)[1:] - k_obs[1:]))),
						float(np.max(np.abs(cand_probs.sum(axis=0) - d_obs))),
					)
					if cand_err < cur_err:
						params = cand_params
						probs_opt = cand_probs
						accepted = True
						break
					alpha_step *= 0.5
				if not accepted:
					break

		return probs_opt

	@staticmethod
	def _pair_pvalues_batch(
		p_matrix: npt.NDArray[np.float64],
		u_indices: npt.NDArray[np.intp],
		v_indices: npt.NDArray[np.intp],
		v_obs_vals: npt.NDArray[np.int64],
		batch_size: int = 4096,
	) -> npt.NDArray[np.float64]:
		"""Compute right-tail Poisson-binomial p-values in memory-bounded batches."""
		n_pairs: int = len(u_indices)
		pvals: npt.NDArray[np.float64] = np.empty(n_pairs, dtype=np.float64)

		for start in range(0, n_pairs, batch_size):
			end: int = min(start + batch_size, n_pairs)
			u_slice: npt.NDArray[np.intp] = u_indices[start:end]
			v_slice: npt.NDArray[np.intp] = v_indices[start:end]
			v_slice_obs: npt.NDArray[np.int64] = v_obs_vals[start:end]

			q_batch: npt.NDArray[np.float64] = (p_matrix[:, u_slice] * p_matrix[:, v_slice]).T
			q_batch = np.clip(q_batch, 0.0, 1.0)

			# Count deterministic q == 1.0 contributions and isolate remaining stochastic probs
			det_mask: npt.NDArray[np.bool_] = q_batch >= 1.0 - 1e-15
			n_det: npt.NDArray[np.int64] = det_mask.sum(axis=1, dtype=np.int64)
			q_stoch: npt.NDArray[np.float64] = np.where(det_mask, 0.0, q_batch)
			n_pos_stoch: npt.NDArray[np.int64] = (q_stoch > 0.0).sum(axis=1, dtype=np.int64)

			rem_obs: npt.NDArray[np.int64] = v_slice_obs - n_det
			batch_pvals: npt.NDArray[np.float64] = np.ones(end - start, dtype=np.float64)

			impossible_mask: npt.NDArray[np.bool_] = rem_obs > n_pos_stoch
			stoch_mask: npt.NDArray[np.bool_] = (rem_obs > 0) & (~impossible_mask)

			batch_pvals[impossible_mask] = 0.0
			if np.any(stoch_mask):
				sf_vals: npt.NDArray[np.float64] = stats.poisson_binom.sf(
					rem_obs[stoch_mask] - 1,
					q_stoch[stoch_mask],
				)
				batch_pvals[stoch_mask] = np.clip(sf_vals, 0.0, 1.0)

			pvals[start:end] = batch_pvals

		return pvals

	def _cooccurring_pairs(
		self,
	) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp], npt.NDArray[np.int64]]:
		"""Return upper-triangular index pairs and observed co-occurrence counts for v_obs > 0."""
		n_cols: int = len(self._col_labels)
		if n_cols < 2:
			empty_idx: npt.NDArray[np.intp] = np.empty(0, dtype=np.intp)
			empty_cnt: npt.NDArray[np.int64] = np.empty(0, dtype=np.int64)
			return empty_idx, empty_idx, empty_cnt

		v_obs_matrix: npt.NDArray[np.int64] = self.biadj_.T @ self.biadj_
		triu_u: npt.NDArray[np.intp]
		triu_v: npt.NDArray[np.intp]
		triu_u, triu_v = np.triu_indices(n_cols, k=1)
		v_obs_pairs: npt.NDArray[np.int64] = v_obs_matrix[triu_u, triu_v]
		tested_mask: npt.NDArray[np.bool_] = v_obs_pairs > 0
		return triu_u[tested_mask], triu_v[tested_mask], v_obs_pairs[tested_mask]

	def compute_pair_pvalues(
		self,
	) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
		"""Compute raw Poisson-binomial p-values and BH-FDR q-values for all co-occurring pairs."""
		if self.prob_matrix_ is None:
			raise RuntimeError(
				"BiCMBackbone must be fitted with .fit() before calling .compute_pair_pvalues()."
			)

		u_tested: npt.NDArray[np.intp]
		v_tested: npt.NDArray[np.intp]
		v_obs_tested: npt.NDArray[np.int64]
		u_tested, v_tested, v_obs_tested = self._cooccurring_pairs()
		if u_tested.size == 0:
			empty_f: npt.NDArray[np.float64] = np.empty(0, dtype=np.float64)
			return empty_f, empty_f.copy()

		pvals: npt.NDArray[np.float64] = self._pair_pvalues_batch(
			self.prob_matrix_,
			u_tested,
			v_tested,
			v_obs_tested,
		)
		qvals: npt.NDArray[np.float64] = stats.false_discovery_control(pvals, method="bh")
		return pvals, qvals

	def extract(self, alpha: float = 0.05, fdr: bool = True) -> nx.Graph:
		"""Extract statistically validated co-occurrence backbone with optional BH FDR."""
		if self.prob_matrix_ is None:
			raise RuntimeError("BiCMBackbone must be fitted with .fit() before calling .extract().")

		graph: nx.Graph = nx.Graph()
		graph.add_nodes_from(self._col_labels)

		u_tested: npt.NDArray[np.intp]
		v_tested: npt.NDArray[np.intp]
		v_obs_tested: npt.NDArray[np.int64]
		u_tested, v_tested, v_obs_tested = self._cooccurring_pairs()
		if u_tested.size == 0:
			return gc.graph_sort_nodes_by_id(graph)

		pvals: npt.NDArray[np.float64]
		qvals: npt.NDArray[np.float64]
		pvals, qvals = self.compute_pair_pvalues()

		criterion: npt.NDArray[np.float64] = qvals if fdr else pvals
		keep_mask: npt.NDArray[np.bool_] = criterion < alpha

		for u_idx, v_idx, v_val, pval, qval in zip(
			u_tested[keep_mask],
			v_tested[keep_mask],
			v_obs_tested[keep_mask],
			pvals[keep_mask],
			qvals[keep_mask],
			strict=True,
		):
			graph.add_edge(
				self._col_labels[int(u_idx)],
				self._col_labels[int(v_idx)],
				weight=float(v_val),
				pvalue=float(pval),
				qvalue=float(qval),
			)

		return gc.graph_sort_nodes_by_id(graph)
