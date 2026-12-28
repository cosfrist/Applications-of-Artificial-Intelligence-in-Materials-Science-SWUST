本目录为第9讲随机森林的独立审计数据（gzip）。
entry_index.csv：global_idx（0—378，本讲 379 条快照的行序）↔ entry_id / formula /
  csv_row_1based（源 CSV 的 1 起行号）/ y。下面所有「global」编号都指这一列。
bootstrap_members.csv.gz：每棵树一行。local_positions 是相对**本森林 fit 子集**
  （见 trees.jsonl.gz 的 meta.fit_global_indices，升序）的位置序号，global_indices
  是把 local_positions 映射回 entry_index.csv 的全局行号；两者都含重复（有放回抽样）。
trees.jsonl.gz：每个森林一行 JSON，meta 含 protocol / outer_fold / stage / candidate /
  params / seed_base / protocol_index / inner_slot / n_trees / n_fit /
  fit_global_indices（升序全局行号）；trees 为 32 棵树的节点结构（feats、feature、
  threshold、n、mean、sse、n_left、left/right；leaf=true 时给 value）。
stage 与 candidate：inner0..inner2（内层候选选择，candidate = 8 组之一）、
  outer（外层全训练重 fit，candidate = 选中组）、dev-inner0..dev-inner2 与 dev
  （开发解释的选型与最终模型）。同一 stage 下有 8 个候选时靠 candidate 区分。
读法：gzip.open(path, "rt", encoding="utf-8")，逐行 csv / json.loads。
