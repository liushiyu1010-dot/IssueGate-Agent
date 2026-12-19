const $ = (id) => document.getElementById(id);
const labels = {
  docs_help:"文档答疑", needs_info:"需要补充信息", duplicate_review:"关联问题复核", ready_for_coding:"可进入开发", decline:"暂不处理",
  bug:"Bug", performance:"性能问题", test_flake:"测试偶发失败", feature:"功能建议", question:"使用咨询", documentation:"文档问题", unknown:"待判断",
  confirmed_duplicate:"确认重复", possibly_related:"可能相关", no_clear_relation:"无明显关联"
};
const stopLabels = {
  sufficient_evidence:"证据充分", replan_limit:"达到重规划上限", budget_exhausted:"工具调用预算耗尽", timeout:"接近总时限", no_relevant_tool:"无可执行检索工具"
};
const methodLabels = { hybrid:"混合检索", bm25:"关键词", vector:"语义", direct:"直接获取" };
let timer, embeddingTimer, toastTimer; let modelEnabled = false; let busy = false;
let currentAnalysis = null;
const reviewLabels = {pending:"待人工确认", confirmed_duplicate:"已人工确认重复", rejected_duplicate:"已人工确认非重复"};
function renderCandidates(data) {
  return (data.possibly_related || []).map(x => {
    const review = (data.human_reviews || []).find(r => r.evidence_id === x.evidence_id);
    const status = review?.decision || "pending";
    return `<article class="review-candidate"><a class="source" href="${safeUrl(x.url)}" target="_blank" rel="noreferrer"><span>${reviewLabels[status]}</span><strong>#${escapeHtml(x.issue_number)} ${escapeHtml(x.title)}</strong><small>${escapeHtml(x.reason)}</small></a>
      ${review ? `<p class="fine-print">人工判断仅保存在本地，不会修改 GitHub。</p>
      ${review.reviewed_at ? `<p class="review-status">${escapeHtml(review.reviewer)} · ${escapeHtml(new Date(review.reviewed_at).toLocaleString())}<br>${escapeHtml(review.reason || "未填写原因")}</p>` : ""}
      <label class="review-reason">审核原因（选填）<textarea maxlength="2000" data-review-reason="${escapeHtml(review.review_id)}">${escapeHtml(review.reason)}</textarea></label>
      <div class="review-actions"><button type="button" data-review-id="${escapeHtml(review.review_id)}" data-decision="confirmed_duplicate">确认重复</button><button type="button" data-review-id="${escapeHtml(review.review_id)}" data-decision="rejected_duplicate">不是重复，继续处理</button></div>` : ""}</article>`;
  }).join("") || '<p class="muted">未发现可能相关的候选 Issue</p>';
}
function escapeHtml(value="") { return String(value).replace(/[&<>'"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;","'":"&#39;",'"':"&quot;"}[c])); }
function duration(ms) { const value = Math.max(0, Number(ms) || 0); return value < 1000 ? `${Math.round(value)} 毫秒` : `${(value / 1000).toFixed(1)} 秒`; }
function safeUrl(value) { try { const url = new URL(value); return ["https:", "http:"].includes(url.protocol) ? escapeHtml(url.href) : "#"; } catch { return "#"; } }
function loading(active) {
  busy = active;
  $("progress").classList.toggle("hidden", !active);
  $("analysisForm").setAttribute("aria-busy", String(active));
  $("analyzeBtn").disabled = active;
  $("demoBtn").disabled = active;
  $("modelSelect").disabled = active || !modelEnabled;
  clearInterval(timer);
  if (active) {
    $("result").classList.add("hidden");
    $("emptyState").classList.add("hidden");
    $("error").classList.add("hidden");
    const started = performance.now();
    const update = () => { $("progressText").textContent = `已等待 ${duration(performance.now() - started)} · 正在等待服务器返回完整分析结果`; };
    update(); timer = setInterval(update, 1000);
  }
}
function selectTab(name, focus = false) {
  document.querySelectorAll("[data-tab]").forEach(tab => {
    const selected = tab.dataset.tab === name;
    tab.setAttribute("aria-selected", String(selected));
    tab.tabIndex = selected ? 0 : -1;
    $(tab.getAttribute("aria-controls")).hidden = !selected;
    if (selected && focus) tab.focus();
  });
}
function toast(message) {
  clearTimeout(toastTimer); $("toast").textContent = message;
  $("toast").classList.remove("hidden");
  toastTimer = setTimeout(() => $("toast").classList.add("hidden"), 3000);
}
async function copyContent(id) {
  try { await navigator.clipboard.writeText($(id).textContent); toast("已复制到剪贴板"); }
  catch { toast("复制未成功，请选中文字手动复制。"); }
}
function list(items=[],empty="暂无"){return items.length?items.map(x=>`<li>${escapeHtml(x)}</li>`).join(""):`<li class="muted">${escapeHtml(empty)}</li>`;}
function rows(items){return Object.entries(items||{}).map(([k,v])=>`<div class="detail-row"><span>${escapeHtml(k)}</span><strong>${escapeHtml(v)}</strong></div>`).join("");}
function percent(v){return `${Math.round(Math.max(0,Math.min(1,Number(v)||0))*100)}%`;}
function renderMaintenance(plan) {
  if (!plan) return "";
  const hypotheses = (plan.root_cause_hypotheses || []).map(x => `
    <div class="hypothesis"><span>根因假设 · ${percent(x.confidence)}</span>
      <strong>${escapeHtml(x.description)}</strong>
      <small>依据：${escapeHtml((x.evidence_ids || []).join("、") || "未提供引用")}</small>
      <small>验证：${escapeHtml(x.verification)}</small>
      ${(x.counter_evidence || []).length ? `<small>反证与限制：${escapeHtml(x.counter_evidence.join("；"))}</small>` : ""}
    </div>`).join("");
  const code = (plan.affected_code || []).map(x => `<div class="code-ref">
    <code>${escapeHtml(x.path)}${x.symbol ? ` :: ${escapeHtml(x.symbol)}` : ""}</code>
    <small>SHA ${escapeHtml(x.commit_sha || "未提供")} · ${escapeHtml(x.reason)}</small>
  </div>`).join("");
  return `<h3>问题机制</h3><p>${escapeHtml(plan.problem_mechanism)}</p>${hypotheses}
    <h4>代码范围</h4>${code || '<p class="muted">尚无可验证代码位置，需继续定位。</p>'}
    <h4>推荐方案</h4><p>${escapeHtml(plan.recommended_approach)}</p>
    <h4>备选方案</h4><ul>${list(plan.alternative_approaches)}</ul>
    <h4>实施步骤</h4><ol>${list(plan.implementation_steps)}</ol>
    <h4>测试计划</h4><ul>${list(plan.test_plan)}</ul>
    <h4>验收标准</h4><ul>${list(plan.acceptance_criteria)}</ul>
    <h4>风险与待确认问题</h4><ul>${list([...(plan.risks || []), ...(plan.open_questions || [])])}</ul>`;
}
function renderOverviewPlan(plan) {
  $("overviewPlan").classList.toggle("hidden", !plan);
  $("planApproach").textContent = plan?.recommended_approach || "";
  $("planSteps").innerHTML = plan ? list((plan.implementation_steps || []).slice(0, 3), "实施步骤待明确") : "";
  $("openPlanBtn").textContent = plan ? `完整方案 · ${(plan.test_plan || []).length} 项测试` : "查看完整方案";
}
function render(data){
  currentAnalysis = data;
  if (data.analysis_id) { try { localStorage.setItem("issuegate-analysis", data.analysis_id); } catch {} }
  loading(false); $("emptyState").classList.add("hidden"); $("result").classList.remove("hidden"); selectTab("overview");
  $("issueTitle").textContent=`#${data.issue.number} · ${data.issue.title}`;
  $("routeBadge").textContent=labels[data.route]||data.route; $("routeBadge").className=`route-badge ${data.route}`;
  const usedModel=["model","deepseek"].includes(data.analysis_mode);
  $("modelExecution").textContent=usedModel?`${data.model_used} 已参与生成 · ${duration(data.model_latency_ms)}`:(data.analysis_mode==="rule_fallback"?"模型失败 · 规则回退":"规则模式");
  $("modelExecution").className=`model-execution ${data.analysis_mode}`;
  $("modeDescription").textContent=data.analysis_mode==="deepseek"?"DeepSeek 已完成检索规划和证据约束的维护方案生成。":data.analysis_mode==="rule_fallback"?"本结果仅来自规则判断，不包含推测性的开发维护方案。":"本结果来自确定性规则分析。";
  $("modeBanner").className=`mode-banner ${data.analysis_mode}`;
  $("category").textContent=labels[data.category]||data.category; $("confidence").textContent=percent(data.confidence); $("toolCalls").textContent=`${data.tool_calls} 次`; $("elapsed").textContent=duration(data.elapsed_ms);
  $("conclusion").textContent=data.conclusion;
  const actions = data.decision?.maintainer_actions?.length ? data.decision.maintainer_actions : [data.next_action];
  $("nextAction").innerHTML = `<div class="card-label">后续动作</div><ol>${list(actions.filter(Boolean), "维护者核验后决定后续处理")}</ol>`;
  renderOverviewPlan(data.maintenance_plan);
  const d=data.decision; $("decisionCard").classList.toggle("hidden",!d);
  if(d){$("decisionSummary").innerHTML=rows({"准入结论":labels[d.disposition]||d.disposition,"优先级":d.priority,"证据充分度":({sufficient:"充分",partial:"部分充分",insufficient:"不足"}[d.evidence_sufficiency] || d.evidence_sufficiency),"影响范围":d.impact_scope?.join("、")||"未明确"}); $("decisionRationale").innerHTML=(d.rationale||[]).map(x=>`<div class="rationale"><strong>${escapeHtml(x.text)}</strong><small>证据：${escapeHtml(x.evidence_ids.join("、"))}</small></div>`).join("");}
  const cl={classification:"分类一致性",completeness:"信息完整度",evidence_relevance:"证据词项覆盖",code_localization:"代码定位",constraint_satisfaction:"约束满足度"};
  $("confidenceBreakdown").innerHTML=data.confidence_breakdown?Object.entries(cl).map(([k,l])=>`<div class="score-row"><span>${l}</span><div><i style="width:${percent(data.confidence_breakdown[k])}"></i></div><strong>${percent(data.confidence_breakdown[k])}</strong></div>`).join(""):'<p class="muted">规则模式不提供分项置信度</p>';
  const tl={model_plan:"模型检索规划",retrieval:"GitHub 检索",model_synthesis:"模型方案生成",model_total:"模型合计",total:"全流程"};
  $("timingBreakdown").innerHTML=rows(Object.fromEntries(Object.entries(data.timing_breakdown_ms||{}).map(([k,v])=>[tl[k]||k,duration(v)])));
  $("missing").innerHTML=list(data.missing_information,"信息完整，无必填项缺失");
  const pct=(v)=>v==null||v===undefined?"—":`${(v*100).toFixed(0)}%`;
  $("possiblyRelated").innerHTML = renderCandidates(data);
  $("related").innerHTML=data.related_issues.length?data.related_issues.map(x=>`<a class="source" href="${safeUrl(x.url)}" target="_blank" rel="noreferrer"><span>${escapeHtml(labels[x.relation]||x.relation)}</span><strong>#${escapeHtml(x.number)} ${escapeHtml(x.title)}</strong><small>${escapeHtml(x.reason)}</small></a>`).join(""):'<p class="muted">未发现需要复核的关联 Issue</p>';
  const needsReview = Boolean(data.needs_human_review);
  $("humanReview").classList.toggle("hidden", !needsReview);
  if (needsReview) $("humanReviewReasons").innerHTML = list(data.human_review_reasons || [], "需维护者核验");
  const agentSummary = {};
  if (data.stop_reason) agentSummary["停止原因"] = stopLabels[data.stop_reason] || data.stop_reason;
  if (data.replan_count) agentSummary["重规划次数"] = `${data.replan_count} 次`;
  if ((data.retrieval_methods_used || []).length) agentSummary["已用检索方式"] = data.retrieval_methods_used.map(m => methodLabels[m] || m).join(" + ");
  if ((data.eval_trace || []).length) agentSummary["证据评估轮次"] = `${data.eval_trace.length} 轮`;
  $("agentSummaryCard").classList.toggle("hidden", !Object.keys(agentSummary).length);
  $("agentSummary").innerHTML = rows(agentSummary);
  $("toolTrace").innerHTML=(data.tool_trace||[]).length?data.tool_trace.map((x,i)=>`<div class="trace-item"><span>${i+1}</span><strong>${escapeHtml(x.tool)}</strong><small>${escapeHtml(x.query||"")} · ${escapeHtml(methodLabels[x.retrieval_method]||x.retrieval_method||"直接")} · ${duration(x.duration_ms)} · ${(x.result_ids||[]).length} 条结果</small></div>`).join(""):'<p class="muted">没有执行外部检索工具</p>';
  const cited = (data.evidence || []).filter(x => (data.citation_ids || []).includes(x.id));
  const kinds = {current_issue:"当前 Issue", code:"源码", document:"文档", repository:"仓库", docs:"文档", issue:"历史 Issue", discussion:"讨论"};
  $("evidence").innerHTML = cited.length ? cited.map(x => `<article class="evidence-item"><div class="evidence-type">${escapeHtml(kinds[x.kind] || x.kind)} · ${escapeHtml(x.id)}</div>${x.path ? `<p><code>${escapeHtml(x.path)}${x.line_start ? ` · L${escapeHtml(x.line_start)}–L${escapeHtml(x.line_end || x.line_start)}` : ""}</code>${x.commit_sha ? `<br>Commit ${escapeHtml(x.commit_sha)}` : ""}</p>` : ""}<div class="evidence-title"><strong>${escapeHtml(x.title)}</strong><a href="${safeUrl(x.url)}" target="_blank" rel="noreferrer">打开来源 ↗</a></div><p>${escapeHtml((x.excerpt || "").slice(0, 180))}</p><details><summary>查看引用原文</summary><pre>${escapeHtml(x.excerpt || "暂无原文")}</pre></details></article>`).join("") : '<p class="muted">本次没有可展示的引用来源，请结合当前 Issue 核验结论。</p>';
  $("noPlan").classList.toggle("hidden", Boolean(data.maintenance_plan));
  $("maintenanceCard").classList.toggle("hidden",!data.maintenance_plan); $("maintenancePlan").innerHTML=renderMaintenance(data.maintenance_plan);
  $("reply").textContent=data.reply_draft; const packet=data.maintenance_plan?.coding_agent_packet||data.coding_packet; $("packetCard").classList.toggle("hidden",!packet); if(packet)$("packet").textContent=JSON.stringify(packet,null,2);
}
async function request(url, body) {
  if (busy) return;
  loading(true);
  try {
    const response = await fetch(url, {method:"POST", headers:{"Content-Type":"application/json"}, body:body ? JSON.stringify(body) : undefined});
    let data;
    try { data = await response.json(); } catch { throw new Error("服务器未返回有效结果，请稍后重试。"); }
    if (!response.ok) {
      const detail = typeof data.detail === "string" ? data.detail : "请求未完成，请检查 Issue 链接与服务配置后重试。";
      throw new Error(detail);
    }
    render(data);
    if (url === "/api/demo") {
      $("modelExecution").textContent = "内置演示 · 未调用大模型";
      $("modeDescription").textContent = "这是离线演示结果，用于了解审核流程。真实分析请提交 Issue 链接。";
    }
    $("result").focus({preventScroll:true});
    $("result").scrollIntoView({behavior:window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "instant" : "smooth", block:"start"});
  } catch (error) {
    loading(false);
    $("error").textContent = error.message;
    $("error").classList.remove("hidden");
    $("emptyState").classList.remove("hidden");
  }
}
async function loadModels() {
  const select = $("modelSelect"), status = $("modelStatus");
  try {
    const response = await fetch("/api/models"), data = await response.json();
    if (!response.ok) throw new Error();
    select.replaceChildren();
    data.models.forEach(m => {
      const option = new Option(`${m.name}${m.recommended ? "（推荐）" : ""}`, m.id);
      option.selected = m.id === data.default_model; select.appendChild(option);
    });
    modelEnabled = Boolean(data.llm_enabled && data.models.length);
    if (!modelEnabled) select.replaceChildren(new Option("规则模式 · 未接入模型", ""));
    select.disabled = busy || !modelEnabled;
    status.textContent = data.message;
    status.className = ["remote","verified"].includes(data.source) ? "model-ok" : "model-note";
  } catch {
    select.replaceChildren(new Option("规则模式", "")); select.disabled = true; modelEnabled = false;
    status.textContent = "模型列表暂时不可用，仍可使用规则模式分析。"; status.className = "model-note";
  }
}
async function loadEmbeddingStatus() {
  const status = $("embeddingStatus");
  if (!status) return;
  try {
    const response = await fetch("/api/embedding-status");
    const data = await response.json();
    if (!response.ok) throw new Error();
    if (data.status === "ready") {
      status.textContent = "语义检索已启用。";
      status.className = "model-ok";
      clearInterval(embeddingTimer);
    } else if (data.status === "failed") {
      status.textContent = "语义模型准备失败，当前使用快速关键词检索。";
      status.className = "model-note";
      clearInterval(embeddingTimer);
    } else if (data.status === "disabled") {
      status.textContent = "当前使用快速关键词检索。";
      status.className = "model-note";
      clearInterval(embeddingTimer);
    } else {
      status.textContent = "语义模型准备中，当前使用快速关键词检索。";
      status.className = "model-note";
    }
  } catch {
    status.textContent = "语义检索状态暂不可用，当前仍可进行分析。";
    status.className = "model-note";
  }
}$("analysisForm").addEventListener("submit", event => {
  event.preventDefault();
  request("/api/analyze", {issue_url:$("issueUrl").value.trim(), github_token:$("token").value.trim() || null, model:modelEnabled ? $("modelSelect").value : null});
});
$("demoBtn").addEventListener("click", () => request("/api/demo"));
$("copyBtn").addEventListener("click", () => copyContent("reply"));
$("copyPacketBtn").addEventListener("click", () => copyContent("packet"));
$("openPlanBtn").addEventListener("click", () => {
  selectTab("plan", true);
  $("tab-plan").scrollIntoView({block:"start", behavior:"instant"});
});
const tabs = [...document.querySelectorAll("[data-tab]")];
tabs.forEach((tab, index) => {
  tab.addEventListener("click", () => selectTab(tab.dataset.tab));
  tab.addEventListener("keydown", event => {
    const next = {ArrowRight:(index+1)%tabs.length, ArrowLeft:(index+tabs.length-1)%tabs.length, Home:0, End:tabs.length-1}[event.key];
    if (next !== undefined) { event.preventDefault(); selectTab(tabs[next].dataset.tab, true); }
  });
});
document.querySelector('a[href="#guide"]').addEventListener("click", () => { $("guide").open = true; });
loadModels();
loadEmbeddingStatus();
embeddingTimer = setInterval(loadEmbeddingStatus, 3000);

$("possiblyRelated").addEventListener("click", async event => {
  const button = event.target.closest("button[data-review-id]");
  if (!button || busy) return;
  const review = currentAnalysis?.human_reviews?.find(r => r.review_id === button.dataset.reviewId);
  if (!review) return;
  const reason = button.closest("article").querySelector("textarea").value;
  busy = true;
  document.querySelectorAll(".review-actions button").forEach(b => b.disabled = true);
  $("analyzeBtn").disabled = true; $("demoBtn").disabled = true;
  try {
    const response = await fetch(`/api/reviews/${encodeURIComponent(review.review_id)}/decision`, {
      method:"POST", headers:{"Content-Type":"application/json"},
      body:JSON.stringify({decision:button.dataset.decision, reason, reviewer:"本地维护者", expected_version:review.version})
    });
    const data = await response.json();
    if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "审核保存失败，请重试");
    render(data); toast("人工审核已保存");
  } catch (error) { toast(error.message); }
  finally {
    busy = false;
    document.querySelectorAll(".review-actions button").forEach(b => b.disabled = false);
    $("analyzeBtn").disabled = false; $("demoBtn").disabled = false;
  }
});

async function restoreAnalysis() {
  let id; try { id = localStorage.getItem("issuegate-analysis"); } catch { return; }
  if (!id) return;
  try {
    const response = await fetch(`/api/analyses/${encodeURIComponent(id)}`);
    if (response.ok && !busy && !currentAnalysis) render(await response.json());
    else if (response.status === 404) localStorage.removeItem("issuegate-analysis");
  } catch { /* The existing start screen remains usable when offline. */ }
}
restoreAnalysis();
