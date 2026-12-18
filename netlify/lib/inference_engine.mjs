/**
 * Pure JavaScript AgriPulse-XAI 360 Multi-Model Inference, Exact TreeSHAP,
 * Mondrian Split Conformal & Agronomic Advisory Engine.
 * Runs inside Netlify Functions (Node.js) with exact parity to src/inference.py.
 */

// ---------------------------------------------------------------------------
// Math & Activation Helpers (PyTorch / Float32 parity)
// ---------------------------------------------------------------------------

function erfApprox(x) {
  const sign = x < 0 ? -1 : 1;
  const ax = Math.abs(x);
  const t = 1.0 / (1.0 + 0.3275911 * ax);
  const y =
    1.0 -
    ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) *
      t *
      Math.exp(-ax * ax);
  return sign * y;
}

function geluExact(x) {
  return 0.5 * x * (1.0 + erfApprox(x * Math.SQRT1_2));
}

function sigmoid(x) {
  return x >= 0 ? 1.0 / (1.0 + Math.exp(-x)) : Math.exp(x) / (1.0 + Math.exp(x));
}

function softmax1D(arr) {
  let maxV = -Infinity;
  for (let i = 0; i < arr.length; i++) if (arr[i] > maxV) maxV = arr[i];
  const out = new Float64Array(arr.length);
  let sum = 0.0;
  for (let i = 0; i < arr.length; i++) {
    const e = Math.exp(arr[i] - maxV);
    out[i] = e;
    sum += e;
  }
  const inv = 1.0 / sum;
  for (let i = 0; i < arr.length; i++) out[i] *= inv;
  return out;
}

function layerNorm1D(vec, weight, bias, eps = 1e-5) {
  const n = vec.length;
  let mean = 0.0;
  for (let i = 0; i < n; i++) mean += vec[i];
  mean /= n;
  let varSum = 0.0;
  for (let i = 0; i < n; i++) {
    const d = vec[i] - mean;
    varSum += d * d;
  }
  const invStd = 1.0 / Math.sqrt(varSum / n + eps);
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    out[i] = (vec[i] - mean) * invStd * weight[i] + bias[i];
  }
  return out;
}

function batchNorm1D(vec, weight, bias, runningMean, runningVar, eps = 1e-5) {
  const n = vec.length;
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    out[i] = ((vec[i] - runningMean[i]) / Math.sqrt(runningVar[i] + eps)) * weight[i] + bias[i];
  }
  return out;
}

function linear1D(vec, weight2D, bias) {
  const outDim = weight2D.length;
  const inDim = vec.length;
  const out = new Float64Array(outDim);
  for (let o = 0; o < outDim; o++) {
    const wRow = weight2D[o];
    let s = bias ? bias[o] : 0.0;
    for (let i = 0; i < inDim; i++) s += wRow[i] * vec[i];
    out[o] = s;
  }
  return out;
}

// ---------------------------------------------------------------------------
// 1. LightGBM Prediction + Exact Lundberg tree_path_dependent TreeSHAP
// ---------------------------------------------------------------------------

function parseLgbCatSets(treeNode, catSetMap) {
  if (treeNode.v !== undefined) return;
  if (treeNode.dt === "==" && typeof treeNode.t === "string") {
    catSetMap.set(treeNode, new Set(treeNode.t.split("||").map((x) => Number(x))));
  }
  parseLgbCatSets(treeNode.l, catSetMap);
  parseLgbCatSets(treeNode.r, catSetMap);
}

function evalLgbTree(node, xVec, catCodes, catSetMap) {
  let cur = node;
  while (cur.v === undefined) {
    if (cur.dt === "==") {
      const code = catCodes[cur.f];
      const allowed = catSetMap.get(cur);
      cur = code >= 0 && allowed.has(code) ? cur.l : cur.r;
    } else {
      const val = xVec[cur.f];
      if (Number.isNaN(val)) {
        cur = cur.dl ? cur.l : cur.r;
      } else {
        cur = val <= cur.t ? cur.l : cur.r;
      }
    }
  }
  return cur.v;
}

function predictLightGBM(model, xVec, catCodes, catSetMap) {
  let s = 0.0;
  const trees = model.trees;
  for (let i = 0; i < trees.length; i++) {
    s += evalLgbTree(trees[i], xVec, catCodes, catSetMap);
  }
  if (model.average_output && trees.length > 0) s /= trees.length;
  return s;
}

// Lundberg Algorithm 2 (exact path-dependent TreeSHAP)
function extendPath(uniquePath, zeroFraction, oneFraction, featureIndex) {
  const depth = uniquePath.length;
  const next = uniquePath.map((p) => ({ d: p.d, z: p.z, o: p.o, w: p.w }));
  next.push({ d: featureIndex, z: zeroFraction, o: oneFraction, w: depth === 0 ? 1.0 : 0.0 });
  for (let i = depth - 1; i >= 0; i--) {
    next[i + 1].w += (oneFraction * next[i].w * (i + 1)) / (depth + 1);
    next[i].w = (zeroFraction * next[i].w * (depth - i)) / (depth + 1);
  }
  return next;
}

function unwindPath(uniquePath, i) {
  const depth = uniquePath.length - 1;
  const n = uniquePath[depth].w;
  const oneFraction = uniquePath[i].o;
  const zeroFraction = uniquePath[i].z;
  const next = uniquePath.slice(0, depth).map((p) => ({ d: p.d, z: p.z, o: p.o, w: p.w }));
  let rem = n;
  if (oneFraction !== 0.0) {
    for (let j = depth - 1; j >= 0; j--) {
      const tmp = next[j].w;
      next[j].w = (rem * (depth + 1)) / ((j + 1) * oneFraction);
      rem = tmp - next[j].w * zeroFraction * ((depth - j) / (depth + 1));
    }
  } else {
    for (let j = depth - 1; j >= 0; j--) {
      next[j].w = (next[j].w * (depth + 1)) / (zeroFraction * (depth - j));
    }
  }
  for (let j = i; j < depth; j++) {
    next[j].d = uniquePath[j + 1].d;
    next[j].z = uniquePath[j + 1].z;
    next[j].o = uniquePath[j + 1].o;
  }
  return next;
}

function unwoundPathSum(uniquePath, i) {
  const depth = uniquePath.length - 1;
  const oneFraction = uniquePath[i].o;
  const zeroFraction = uniquePath[i].z;
  let total = 0.0;
  if (oneFraction !== 0.0) {
    let nextOnePortion = uniquePath[depth].w;
    for (let j = depth - 1; j >= 0; j--) {
      const d = (nextOnePortion * (depth + 1)) / ((j + 1) * oneFraction);
      total += d;
      nextOnePortion = uniquePath[j].w - d * zeroFraction * ((depth - j) / (depth + 1));
    }
  } else {
    for (let j = depth - 1; j >= 0; j--) {
      total += (uniquePath[j].w * (depth + 1)) / (zeroFraction * (depth - j));
    }
  }
  return total;
}

function treeShapRecurse(node, phi, uniquePath, parentZ, parentO, parentFeat, xVec, catCodes, catSetMap) {
  let path = extendPath(uniquePath, parentZ, parentO, parentFeat);
  if (node.v !== undefined) {
    for (let i = 1; i < path.length; i++) {
      const w = unwoundPathSum(path, i);
      phi[path[i].d] += w * (path[i].o - path[i].z) * node.v;
    }
    return;
  }

  let goLeft = false;
  if (node.dt === "==") {
    const code = catCodes[node.f];
    const allowed = catSetMap.get(node);
    goLeft = code >= 0 && allowed.has(code);
  } else {
    const val = xVec[node.f];
    goLeft = Number.isNaN(val) ? node.dl : val <= node.t;
  }

  const hot = goLeft ? node.l : node.r;
  const cold = goLeft ? node.r : node.l;

  let incomingZ = 1.0;
  let incomingO = 1.0;
  const existingIdx = path.findIndex((p, idx) => idx > 0 && p.d === node.f);
  if (existingIdx !== -1) {
    incomingZ = path[existingIdx].z;
    incomingO = path[existingIdx].o;
    path = unwindPath(path, existingIdx);
  }

  const nodeCover = node.c || 1.0;
  const hotZ = ((hot.c || 0.0) / nodeCover) * incomingZ;
  const coldZ = ((cold.c || 0.0) / nodeCover) * incomingZ;

  treeShapRecurse(hot, phi, path, hotZ, incomingO, node.f, xVec, catCodes, catSetMap);
  treeShapRecurse(cold, phi, path, coldZ, 0.0, node.f, xVec, catCodes, catSetMap);
}

function computeLightGBMShap(model, nFeatures, xVec, catCodes, catSetMap) {
  const phi = new Float64Array(nFeatures);
  const trees = model.trees;
  for (let i = 0; i < trees.length; i++) {
    treeShapRecurse(trees[i], phi, [], 1.0, 1.0, -1, xVec, catCodes, catSetMap);
  }
  return phi;
}

// ---------------------------------------------------------------------------
// 2. XGBoost 3.x Prediction
// ---------------------------------------------------------------------------

function buildXgbCatLookup(xgb) {
  return xgb.trees.map((tr) => {
    const nodeSets = new Map();
    for (let k = 0; k < tr.cn.length; k++) {
      const nid = tr.cn[k];
      const seg = tr.cs[k];
      const sz = tr.cz[k];
      const s = new Set();
      for (let m = seg; m < seg + sz; m++) s.add(tr.cats[m]);
      nodeSets.set(nid, s);
    }
    return nodeSets;
  });
}

function predictXGBoost(xgb, xVec, xgbCatLookups) {
  let sum = xgb.base_score;
  const trees = xgb.trees;
  for (let t = 0; t < trees.length; t++) {
    const tr = trees[t];
    const nodeSets = xgbCatLookups[t];
    let nid = 0;
    while (tr.lc[nid] !== -1) {
      const f = tr.si[nid];
      const val = xVec[f];
      let goLeft;
      if (Number.isNaN(val)) {
        goLeft = tr.dl[nid] !== 0;
      } else if (tr.st[nid] === 1) {
        // XGBoost JSON partition: if category is IN partition set -> right child, else left child
        const catSet = nodeSets.get(nid);
        goLeft = !(catSet && catSet.has(val));
      } else {
        goLeft = val < tr.sc[nid];
      }
      nid = goLeft ? tr.lc[nid] : tr.rc[nid];
    }
    sum += tr.bw[nid];
  }
  return sum;
}

// ---------------------------------------------------------------------------
// 3. CatBoost Exact 64-bit BigInt CTR Prediction
// ---------------------------------------------------------------------------

const MASK64 = 0xffffffffffffffffn;
const MAGIC_MULT = 0x4906ba494954cb65n;

function calcHash64(a, b) {
  return (MAGIC_MULT * ((a + MAGIC_MULT * b) & MASK64)) & MASK64;
}

function calcHashes64(binaryFeatures, hashedCats, tci, bi) {
  let result = 0n;
  for (let i = 0; i < tci.length; i++) {
    result = calcHash64(result, hashedCats[tci[i]]);
  }
  for (let i = 0; i < bi.length; i++) {
    const b = bi[i];
    const bf = binaryFeatures[b.bi];
    const bit = b.eq ? (bf === b.v ? 1n : 0n) : bf >= b.v ? 1n : 0n;
    result = calcHash64(result, bit);
  }
  return result;
}

function predictCatBoost(cb, floatFeatures, catStrings) {
  const binaryFeatures = new Int32Array(cb.binary_feature_count);
  let bfIdx = 0;

  for (let i = 0; i < cb.float_feature_borders.length; i++) {
    const borders = cb.float_feature_borders[i];
    if (borders.length > 0) {
      const val = floatFeatures[cb.float_features_index[i]];
      let cnt = 0;
      for (let b = 0; b < borders.length; b++) {
        if (val > borders[b]) cnt++;
      }
      binaryFeatures[bfIdx] = cnt;
      bfIdx++;
    }
  }

  const hashedCats = new Array(cb.cat_feature_count);
  for (let i = 0; i < cb.cat_feature_count; i++) {
    const h = cb.cat_features_hashes[catStrings[i]];
    hashedCats[i] = BigInt(h !== undefined ? h : 0x7fffffff);
  }

  if (cb.one_hot_cat_feature_index.length > 0) {
    const packed = {};
    for (let i = 0; i < cb.cat_feature_count; i++) packed[cb.cat_features_index[i]] = i;
    for (let i = 0; i < cb.one_hot_cat_feature_index.length; i++) {
      const catIdx = packed[cb.one_hot_cat_feature_index[i]];
      const h = hashedCats[catIdx];
      const vals = cb.one_hot_hash_values[i];
      if (vals.length > 0) {
        let oh = 0;
        for (let b = 0; b < vals.length; b++) {
          if (h === BigInt(vals[b])) oh |= b + 1;
        }
        binaryFeatures[bfIdx] = oh;
        bfIdx++;
      }
    }
  }

  if (cb.used_model_ctrs_count > 0) {
    const ctrs = new Float64Array(cb.used_model_ctrs_count);
    let rIdx = 0;
    for (let i = 0; i < cb.compressed_model_ctrs.length; i++) {
      const comp = cb.compressed_model_ctrs[i];
      const ctrHash = calcHashes64(binaryFeatures, hashedCats, comp.tci, comp.bi);
      const hashStr = ctrHash.toString();
      for (let j = 0; j < comp.model_ctrs.length; j++) {
        const ctr = comp.model_ctrs[j];
        const tbl = cb.learn_ctrs[ctr.base_hash];
        const bucket = tbl.ihv[hashStr];
        let val;
        if (bucket === undefined) {
          val = (0 + ctr.prior_num) / (0 + ctr.prior_denom);
        } else if (ctr.base_ctr_type === "BinarizedTargetMeanValue" || ctr.base_ctr_type === "FloatTargetMeanValue") {
          const [sum, count] = tbl.cmh[bucket];
          val = (sum + ctr.prior_num) / (count + ctr.prior_denom);
        } else if (ctr.base_ctr_type === "Counter" || ctr.base_ctr_type === "FeatureFreq") {
          val = (tbl.ct[bucket] + ctr.prior_num) / (tbl.cd + ctr.prior_denom);
        } else if (ctr.base_ctr_type === "Buckets") {
          const tcc = tbl.tcc;
          const good = tbl.ct[bucket * tcc + ctr.target_border_idx];
          let tot = 0;
          for (let c = 0; c < tcc; c++) tot += tbl.ct[bucket * tcc + c];
          val = (good + ctr.prior_num) / (tot + ctr.prior_denom);
        } else {
          const tcc = tbl.tcc;
          if (tcc > 2) {
            let good = 0;
            let tot = 0;
            for (let c = 0; c <= ctr.target_border_idx; c++) tot += tbl.ct[bucket * tcc + c];
            for (let c = ctr.target_border_idx + 1; c < tcc; c++) good += tbl.ct[bucket * tcc + c];
            val = (good + ctr.prior_num) / (tot + good + ctr.prior_denom);
          } else {
            const c0 = tbl.ct[bucket * 2];
            const c1 = tbl.ct[bucket * 2 + 1];
            val = (c1 + ctr.prior_num) / (c0 + c1 + ctr.prior_denom);
          }
        }
        ctrs[rIdx] = (val + ctr.shift) * ctr.scale;
        rIdx++;
      }
    }

    for (let i = 0; i < cb.ctr_feature_borders.length; i++) {
      const borders = cb.ctr_feature_borders[i];
      let cnt = 0;
      const cv = ctrs[i];
      for (let b = 0; b < borders.length; b++) {
        if (cv > borders[b]) cnt++;
      }
      binaryFeatures[bfIdx] = cnt;
      bfIdx++;
    }
  }

  let acc = 0.0;
  let splitPtr = 0;
  let leafPtr = 0;
  for (let t = 0; t < cb.tree_count; t++) {
    const depth = cb.tree_depth[t];
    let idx = 0;
    for (let d = 0; d < depth; d++) {
      const borderVal = cb.tree_split_border[splitPtr + d];
      const fIdx = cb.tree_split_feature_index[splitPtr + d];
      const xorMask = cb.tree_split_xor_mask[splitPtr + d];
      if ((binaryFeatures[fIdx] ^ xorMask) >= borderVal) idx |= 1 << d;
    }
    acc += cb.leaf_values[leafPtr + idx];
    splitPtr += depth;
    leafPtr += 1 << depth;
  }
  return cb.scale * acc + cb.biases[0];
}

// ---------------------------------------------------------------------------
// 4. FTTransformerNet & TabGatedNet Forward Pass (Exact PyTorch Parity)
// ---------------------------------------------------------------------------

function preprocessDL(prep, rowObj) {
  const xNum = new Float64Array(prep.num_cols.length);
  for (let i = 0; i < prep.num_cols.length; i++) {
    const c = prep.num_cols[i];
    const raw = rowObj[c] !== undefined && rowObj[c] !== null ? rowObj[c] : prep.num_medians[c];
    const scaled = Math.fround((Math.fround(raw) - prep.center[i]) / prep.scale[i]);
    xNum[i] = Math.max(-10.0, Math.min(10.0, scaled));
  }
  const xCat = new Int32Array(prep.cat_cols.length);
  for (let j = 0; j < prep.cat_cols.length; j++) {
    const c = prep.cat_cols[j];
    const v = String(rowObj[c]);
    const code = prep.cat_maps[c][v];
    xCat[j] = code !== undefined ? code : 0;
  }
  return { xNum, xCat };
}

function predictFTTransformer(ft, xNum, xCat) {
  const w = ft.weights;
  const D = ft.d_token;
  const nHeads = ft.n_heads;
  const headDim = D / nHeads;
  const seqLen = 1 + xNum.length + xCat.length;

  let tokens = new Array(seqLen);
  tokens[0] = Float64Array.from(w["cls_token"][0][0]);
  for (let i = 0; i < xNum.length; i++) {
    const tok = new Float64Array(D);
    const nw = w["num_weight"][i];
    const nb = w["num_bias"][i];
    const xi = xNum[i];
    for (let d = 0; d < D; d++) tok[d] = xi * nw[d] + nb[d];
    tokens[1 + i] = tok;
  }
  for (let j = 0; j < xCat.length; j++) {
    tokens[1 + xNum.length + j] = Float64Array.from(w[`cat_embeds.${j}.weight`][xCat[j]]);
  }

  for (let l = 0; l < ft.n_layers; l++) {
    const p = `blocks.${l}`;
    const norm1W = w[`${p}.norm1.weight`];
    const norm1B = w[`${p}.norm1.bias`];
    const inProjW = w[`${p}.attn.in_proj_weight`];
    const inProjB = w[`${p}.attn.in_proj_bias`];
    const outProjW = w[`${p}.attn.out_proj.weight`];
    const outProjB = w[`${p}.attn.out_proj.bias`];

    const h1 = tokens.map((t) => layerNorm1D(t, norm1W, norm1B));
    const Q = new Array(seqLen);
    const K = new Array(seqLen);
    const V = new Array(seqLen);
    for (let s = 0; s < seqLen; s++) {
      const qkv = linear1D(h1[s], inProjW, inProjB);
      Q[s] = qkv.slice(0, D);
      K[s] = qkv.slice(D, 2 * D);
      V[s] = qkv.slice(2 * D, 3 * D);
    }

    const scale = 1.0 / Math.sqrt(headDim);
    const attnCat = Array.from({ length: seqLen }, () => new Float64Array(D));
    for (let hd = 0; hd < nHeads; hd++) {
      const off = hd * headDim;
      for (let i = 0; i < seqLen; i++) {
        const scores = new Float64Array(seqLen);
        for (let j = 0; j < seqLen; j++) {
          let dot = 0.0;
          for (let d = 0; d < headDim; d++) dot += Q[i][off + d] * K[j][off + d];
          scores[j] = dot * scale;
        }
        const probs = softmax1D(scores);
        for (let d = 0; d < headDim; d++) {
          let val = 0.0;
          for (let j = 0; j < seqLen; j++) val += probs[j] * V[j][off + d];
          attnCat[i][off + d] = val;
        }
      }
    }

    const afterAttn = new Array(seqLen);
    for (let s = 0; s < seqLen; s++) {
      const proj = linear1D(attnCat[s], outProjW, outProjB);
      const res = new Float64Array(D);
      for (let d = 0; d < D; d++) res[d] = tokens[s][d] + proj[d];
      afterAttn[s] = res;
    }

    const norm2W = w[`${p}.norm2.weight`];
    const norm2B = w[`${p}.norm2.bias`];
    const ff0W = w[`${p}.ffn.0.weight`];
    const ff0B = w[`${p}.ffn.0.bias`];
    const ff3W = w[`${p}.ffn.3.weight`];
    const ff3B = w[`${p}.ffn.3.bias`];

    tokens = afterAttn.map((tok) => {
      const h2 = layerNorm1D(tok, norm2W, norm2B);
      const up = linear1D(h2, ff0W, ff0B);
      const half = up.length >> 1;
      const geglu = new Float64Array(half);
      for (let i = 0; i < half; i++) geglu[i] = up[i] * geluExact(up[i + half]);
      const down = linear1D(geglu, ff3W, ff3B);
      const out = new Float64Array(D);
      for (let d = 0; d < D; d++) out[d] = tok[d] + down[d];
      return out;
    });
  }

  let clsOut = layerNorm1D(tokens[0], w["head.0.weight"], w["head.0.bias"]);
  for (let d = 0; d < clsOut.length; d++) clsOut[d] = geluExact(clsOut[d]);
  return linear1D(clsOut, w["head.2.weight"], w["head.2.bias"])[0];
}

function evalGluBranch(vec, w, prefix) {
  const lin = linear1D(vec, w[`${prefix}.fc.weight`], w[`${prefix}.fc.bias`]);
  const bn = batchNorm1D(
    lin,
    w[`${prefix}.bn.weight`],
    w[`${prefix}.bn.bias`],
    w[`${prefix}.bn.running_mean`],
    w[`${prefix}.bn.running_var`]
  );
  const half = bn.length >> 1;
  const out = new Float64Array(half);
  for (let i = 0; i < half; i++) out[i] = bn[i] * sigmoid(bn[i + half]);
  return out;
}

function predictTabGatedNet(tg, xNum, xCat) {
  const w = tg.weights;
  const parts = [xNum];
  for (let j = 0; j < xCat.length; j++) {
    parts.push(Float64Array.from(w[`cat_embeds.${j}.weight`][xCat[j]]));
  }
  const totalLen = parts.reduce((a, b) => a + b.length, 0);
  const concat = new Float64Array(totalLen);
  let offset = 0;
  for (const p of parts) {
    concat.set(p, offset);
    offset += p.length;
  }

  const x = batchNorm1D(
    concat,
    w["in_norm.weight"],
    w["in_norm.bias"],
    w["in_norm.running_mean"],
    w["in_norm.running_var"]
  );

  let state = x;
  const priorScales = new Float64Array(x.length).fill(1.0);
  let agg = null;

  for (let s = 0; s < tg.n_steps; s++) {
    const logits = linear1D(state, w[`step_attns.${s}.weight`], w[`step_attns.${s}.bias`]);
    for (let i = 0; i < logits.length; i++) logits[i] *= priorScales[i];
    const mask = softmax1D(logits);
    for (let i = 0; i < priorScales.length; i++) {
      priorScales[i] = Math.max(0.05, priorScales[i] * (1.2 - mask[i]));
    }
    const maskedX = new Float64Array(x.length);
    for (let i = 0; i < x.length; i++) maskedX[i] = x[i] * mask[i];

    const h0 = evalGluBranch(maskedX, w, `step_transforms.${s}.0`);
    const h1 = evalGluBranch(h0, w, `step_transforms.${s}.1`);
    if (agg === null) agg = new Float64Array(h1.length);
    for (let i = 0; i < h1.length; i++) agg[i] += Math.max(0.0, h1[i]);
    state = h1;
  }

  let outVec = layerNorm1D(agg, w["head.0.weight"], w["head.0.bias"]);
  for (let i = 0; i < outVec.length; i++) outVec[i] = geluExact(outVec[i]);
  return linear1D(outVec, w["head.2.weight"], w["head.2.bias"])[0];
}

// ---------------------------------------------------------------------------
// 5. Public Inference Engine Wrapper (matches AgriInferenceEngine in Python)
// ---------------------------------------------------------------------------

export class JsAgriInferenceEngine {
  constructor(modelsGbdt, modelsDl) {
    this.gbdt = modelsGbdt;
    this.dl = modelsDl;
    this.schema = modelsGbdt.schema;
    this.summary = modelsGbdt.summary;

    // Pre-parse categorical lookup sets for LightGBM & XGBoost
    this.lgbCatSets = new Map();
    for (const t of modelsGbdt.lightgbm.trees) parseLgbCatSets(t, this.lgbCatSets);

    this.lgbWeatherCatSets = new Map();
    for (const t of modelsGbdt.lightgbm_weather_only.trees) parseLgbCatSets(t, this.lgbWeatherCatSets);

    this.lgbCatMaps = (modelsGbdt.lightgbm.pandas_categorical || []).map((lst) => {
      const m = new Map();
      lst.forEach((v, i) => m.set(String(v), i));
      return m;
    });
    this.lgbWCatMaps = (modelsGbdt.lightgbm_weather_only.pandas_categorical || []).map((lst) => {
      const m = new Map();
      lst.forEach((v, i) => m.set(String(v), i));
      return m;
    });

    this.xgbCatMaps = {};
    for (const c of this.schema.trend_cat_cols) {
      const m = new Map();
      const cats = this.summary.cat_categories[c];
      cats.forEach((v, i) => m.set(String(v), i));
      m.set("__UNK__", cats.length);
      this.xgbCatMaps[c] = m;
    }
    this.xgbCatLookups = buildXgbCatLookup(modelsGbdt.xgboost);

    this.cropBaselineMap = new Map();
    for (const cb of modelsGbdt.crop_baselines) this.cropBaselineMap.set(cb.Crop, cb);
  }

  buildFeatureRow(p) {
    const cropGroup = this.schema.crop_group_map[p.crop] || "Cereal";
    const seasonMonthsMap = { Kharif: 5, Rabi: 5, Autumn: 4, Winter: 4, Summer: 4, "Whole Year": 12 };
    const seasonMonths = seasonMonthsMap[p.season] ?? 5;
    const diurnal = Math.max(0.0, p.temp_max - p.temp_min);
    const aridity = p.rainfall_mm / (p.temp_mean + 10.0);
    const heatExcess = Math.max(0.0, p.temp_max - 35.0);
    const gdd = Math.max(0.0, (p.temp_max + p.temp_min) / 2.0 - 10.0) * seasonMonths * 30.0;
    const rainAnom = ((p.rainfall_mm - p.past_rain_base) / Math.max(p.past_rain_base, 10.0)) * 100.0;
    const tempAnom = p.temp_mean - p.past_temp_base;

    const denomArea = Math.max(p.dist_total_area_lag1, p.area_lag1, 1.0);
    const share = Math.max(0.0, Math.min(1.0, p.area_lag1 / denomArea));
    const areaChg = Math.max(-2.0, Math.min(5.0, (p.area - p.area_lag1) / (p.area_lag1 + 1.0)));

    const netLookup = this.summary.district_network_lookup || {};
    const netDef = netLookup["__DEFAULT__"] || {};
    const netRec = netLookup[`${p.state}|${p.district}`] || netDef;
    const simpsonVal =
      p.dist_simpson_past !== undefined && p.dist_simpson_past !== null
        ? p.dist_simpson_past
        : Number(netDef.Dist_Simpson_Diversity_Past ?? 0.55);
    const degVal =
      p.dist_net_degree !== undefined && p.dist_net_degree !== null
        ? p.dist_net_degree
        : Number(netRec.Dist_Net_Degree_Train ?? 0.0);
    const eigVal =
      p.dist_net_eigen !== undefined && p.dist_net_eigen !== null
        ? p.dist_net_eigen
        : Number(netRec.Dist_Net_Eigenvector_Train ?? 0.0);

    return {
      State_Name: p.state,
      District_Name: p.district,
      Season: p.season,
      Crop: p.crop,
      Crop_Group: cropGroup,
      Yield_Lag1: p.yield_lag1,
      Yield_Lag2: p.yield_roll3_mean,
      Yield_Lag3: p.yield_roll3_mean,
      Yield_Roll3_Mean: p.yield_roll3_mean,
      Yield_Roll3_Std: p.yield_roll3_std,
      Yield_Momentum: p.yield_lag1 - p.yield_roll3_mean,
      Yield_Trend_Slope: p.yield_lag1 - p.yield_roll3_mean,
      Lag1_Minus_Roll3: p.yield_lag1 - p.yield_roll3_mean,
      State_Crop_Expanding_Mean: p.state_crop_mean,
      Area_Lag1: p.area_lag1,
      District_Total_Area_Lag1: Math.max(p.dist_total_area_lag1, p.area_lag1),
      Crop_Area_Share_Lag1: share,
      Area_Change_Pct: areaChg,
      Area: p.area,
      Log_Area: Math.log1p(p.area),
      Latitude: p.lat,
      Longitude: p.lon,
      Years_Since_1997: p.year - 1997,
      Seasonal_Rainfall_mm: p.rainfall_mm,
      Temp_Mean_C: p.temp_mean,
      Temp_Max_C: p.temp_max,
      Temp_Min_C: p.temp_min,
      Diurnal_Temp_Range_C: diurnal,
      Relative_Humidity_pct: p.humidity_pct,
      Solar_Radiation_MJ: p.solar_mj,
      Soil_Wetness_Top: p.soil_wetness,
      Aridity_Moisture_Index: aridity,
      Heat_Stress_Excess_C: heatExcess,
      GDD_Proxy: gdd,
      Past_Rain_Baseline: p.past_rain_base,
      Past_Temp_Baseline: p.past_temp_base,
      Rainfall_Anomaly_Pct: rainAnom,
      Temp_Anomaly_C: tempAnom,
      Dist_Simpson_Diversity_Past: simpsonVal,
      Dist_Net_Degree_Train: degVal,
      Dist_Net_Eigenvector_Train: eigVal,
    };
  }

  predict(featRow, weatherOnly = false) {
    const crop = String(featRow.Crop);
    const area = Number(featRow.Area);
    const scale = Number(this.summary.crop_stds_train[crop] ?? 1.0);
    const q90Map = this.summary.conformal.q90_by_crop;
    const q80Map = this.summary.conformal.q80_by_crop;

    if (weatherOnly) {
      const spCats = this.schema.spatial_cat_cols;
      const wCols = this.schema.climate_geo_num_cols;
      const nCols = spCats.length + wCols.length;
      const xW = new Float64Array(nCols);
      const catCodes = new Int32Array(spCats.length);
      for (let i = 0; i < spCats.length; i++) {
        const val = String(featRow[spCats[i]]);
        const cMap = this.lgbWCatMaps[i];
        const code = cMap.has(val) ? cMap.get(val) : -1;
        catCodes[i] = code;
        xW[i] = code;
      }
      for (let j = 0; j < wCols.length; j++) {
        xW[spCats.length + j] = Math.fround(Number(featRow[wCols[j]]));
      }
      const zW = predictLightGBM(this.gbdt.lightgbm_weather_only, xW, catCodes, this.lgbWeatherCatSets);
      const mu = Number(this.summary.crop_means_train[crop] ?? 1.5);
      const pred = Math.max(0.0, mu + zW * Math.max(scale, 0.1));
      const q90 = (q90Map[crop] ?? 1.0) * 1.45;
      const q80 = (q80Map[crop] ?? 0.7) * 1.45;
      return {
        mode: "Zero-Lag Climate-Only Spatial Inference",
        pred_yield: pred,
        pred_production_t: pred * area,
        lo90: Math.max(0.0, pred - q90),
        hi90: pred + q90,
        lo80: Math.max(0.0, pred - q80),
        hi80: pred + q80,
        model_breakdown: { "LightGBM (Climate-Only)": pred },
        shap_factors: [],
      };
    }

    const anchor = 0.5 * Number(featRow.Yield_Lag1) + 0.5 * Number(featRow.Yield_Roll3_Mean);
    const tCats = this.schema.trend_cat_cols;
    const tNums = this.schema.trend_num_cols;
    const nFeat = tCats.length + tNums.length;

    const xLgb = new Float64Array(nFeat);
    const lgbCatCodes = new Int32Array(tCats.length);
    const xXgb = new Float64Array(nFeat);
    for (let i = 0; i < tCats.length; i++) {
      const col = tCats[i];
      const strVal = String(featRow[col]);
      const lc = this.lgbCatMaps[i];
      const lCode = lc.has(strVal) ? lc.get(strVal) : -1;
      lgbCatCodes[i] = lCode;
      xLgb[i] = lCode;

      const xm = this.xgbCatMaps[col];
      xXgb[i] = xm.has(strVal) ? xm.get(strVal) : xm.get("__UNK__");
    }
    const cbFloat = new Float64Array(tNums.length);
    for (let j = 0; j < tNums.length; j++) {
      const fv = Math.fround(Number(featRow[tNums[j]]));
      xLgb[tCats.length + j] = fv;
      xXgb[tCats.length + j] = fv;
      cbFloat[j] = Number(featRow[tNums[j]]);
    }

    const cbCats = tCats.map((c) => String(featRow[c]));
    const zCb = predictCatBoost(this.gbdt.catboost, cbFloat, cbCats);
    const zLgb = predictLightGBM(this.gbdt.lightgbm, xLgb, lgbCatCodes, this.lgbCatSets);
    const zXgb = predictXGBoost(this.gbdt.xgboost, xXgb, this.xgbCatLookups);

    const { xNum, xCat } = preprocessDL(this.dl.prep, featRow);
    const zFt = predictFTTransformer(this.dl.ft, xNum, xCat);
    const zTg = predictTabGatedNet(this.dl.tg, xNum, xCat);

    const mw = this.summary.meta_weights;
    const zMeta =
      (mw["CatBoost (Optuna-Tuned)"] ?? 0.0) * zCb +
      (mw["LightGBM (Optuna-Tuned)"] ?? 0.0) * zLgb +
      (mw["XGBoost 3.x (Optuna-Tuned)"] ?? 0.0) * zXgb +
      (mw["FT-Transformer (PyTorch)"] ?? 0.0) * zFt +
      (mw["TabGatedNet (PyTorch)"] ?? 0.0) * zTg;

    const pred = Math.max(0.0, anchor + zMeta * scale);
    const q90 = q90Map[crop] ?? 1.0;
    const q80 = q80Map[crop] ?? 0.7;

    const sv = computeLightGBMShap(this.gbdt.lightgbm, nFeat, xLgb, lgbCatCodes, this.lgbCatSets);
    const shapPairs = this.schema.trend_features
      .map((f, idx) => {
        const sl = sv[idx] * scale;
        return { feature: f, value: featRow[f], shap_log: sl, abs_shap: Math.abs(sl) };
      })
      .sort((a, b) => b.abs_shap - a.abs_shap);

    return {
      mode: "Full TerraFormer-Stack + Mondrian Conformal",
      pred_yield: pred,
      pred_production_t: pred * area,
      lo90: Math.max(0.0, pred - q90),
      hi90: pred + q90,
      lo80: Math.max(0.0, pred - q80),
      hi80: pred + q80,
      model_breakdown: {
        "TerraFormer-Stack (Proposed)": pred,
        "CatBoost (Optuna)": Math.max(0.0, anchor + zCb * scale),
        "LightGBM (Optuna)": Math.max(0.0, anchor + zLgb * scale),
        "XGBoost 3.x (Optuna)": Math.max(0.0, anchor + zXgb * scale),
        "FT-Transformer (PyTorch)": Math.max(0.0, anchor + zFt * scale),
        "TabGatedNet (PyTorch)": Math.max(0.0, anchor + zTg * scale),
      },
      shap_factors: shapPairs,
    };
  }

  generateAdvisory(featRow, res) {
    const advisories = [];
    const rainAnom = Number(featRow.Rainfall_Anomaly_Pct);
    const soilWet = Number(featRow.Soil_Wetness_Top);
    const heatEx = Number(featRow.Heat_Stress_Excess_C);
    const crop = String(featRow.Crop);
    const pred = res.pred_yield;
    const lag1 = Number(featRow.Yield_Lag1);

    const cbRow = this.cropBaselineMap.get(crop);
    if (cbRow) {
      const mu = cbRow.Mean_Yield;
      const sd = Math.max(cbRow.Std_Yield, 0.1);
      const zScore = (pred - mu) / sd;
      if (zScore >= 0.4) {
        advisories.push({
          level: "positive",
          title: `High Yield Advantage (Z = +${zScore.toFixed(2)})`,
          detail: `Projected ${crop} yield (${pred.toFixed(2)} t/ha) outperforms the national benchmark (${mu.toFixed(2)} t/ha) under current season conditions.`,
        });
      } else if (zScore <= -0.4) {
        advisories.push({
          level: "warning",
          title: `Below-Baseline Productivity Alert (Z = ${zScore.toFixed(2)})`,
          detail: `Projected ${crop} yield (${pred.toFixed(2)} t/ha) trails historical norms (${mu.toFixed(2)} t/ha). Consider stress-tolerant varieties or crop diversification.`,
        });
      }
    }

    if (soilWet < 0.45 || rainAnom < -15.0) {
      advisories.push({
        level: "danger",
        title: "Moisture Deficit & Supplemental Irrigation Priority",
        detail: `Surface soil wetness (${soilWet.toFixed(2)}) and rainfall anomaly (${rainAnom >= 0 ? "+" : ""}${rainAnom.toFixed(1)}%) indicate root-zone moisture deficit. Prioritize micro-irrigation / life-saving irrigation at flowering and grain-filling.`,
      });
    } else if (rainAnom > 30.0 && soilWet > 0.78) {
      advisories.push({
        level: "warning",
        title: "Excess Moisture & Drainage Risk",
        detail: `Rainfall surplus (${rainAnom >= 0 ? "+" : ""}${rainAnom.toFixed(1)}%) and high soil wetness (${soilWet.toFixed(2)}) increase waterlogging and foliar disease risk; ensure field drainage.`,
      });
    }

    if (heatEx > 2.0) {
      advisories.push({
        level: "danger",
        title: "Terminal Heat-Stress Mitigation Required",
        detail: `Peak temperature exceeds 35 °C threshold by +${heatEx.toFixed(1)} °C. Advance sowing by 10–14 days or deploy heat-tolerant cultivars and mulching.`,
      });
    }

    const deltaLag = ((pred - lag1) / Math.max(lag1, 0.05)) * 100.0;
    if (Math.abs(deltaLag) >= 5.0) {
      const direction = deltaLag > 0 ? "increase" : "decline";
      advisories.push({
        level: "info",
        title: `Projected ${Math.abs(deltaLag).toFixed(1)}% ${direction} vs. Prior Season`,
        detail: `Forecast moves from prior-year ${lag1.toFixed(2)} t/ha to ${pred.toFixed(2)} t/ha (90% Conformal CI: ${res.lo90.toFixed(2)}–${res.hi90.toFixed(2)} t/ha).`,
      });
    }

    if (advisories.length === 0) {
      advisories.push({
        level: "positive",
        title: "Stable Agro-Climatic Regime",
        detail: "Temperature, rainfall, and surface soil moisture lie within favorable operational thresholds for the selected crop.",
      });
    }
    return advisories;
  }
}
