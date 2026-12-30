// Hold the clicked rail in place even when panel height or scroll anchoring changes.
function anchored(tab,action){
 const rail=tab.closest('[role="tablist"],.workflow-rail');if(!rail)return action();
 const top=rail.getBoundingClientRect().top;action();
 const restore=()=>{if(rail.isConnected&&rail.getClientRects().length)window.scrollBy({top:rail.getBoundingClientRect().top-top,behavior:'instant'});};
 restore();requestAnimationFrame(()=>{restore();requestAnimationFrame(restore);});
}
export function syncTabSelection(tabs, isActive) {
  for (const tab of tabs) {
    const active = Boolean(isActive(tab));
    tab.setAttribute("aria-selected", String(active));
    tab.tabIndex = active ? 0 : -1;
  }
}

export function installWorkspaceNavigation({
  workflowSteps,
  evidenceSteps,
  auditTabs,
  moduleTabs,
  explorerTabs,
  onWorkspace,
  onAudit,
  onModule,
  onLockedModule,
  onExplorer,
}) {
  for (const step of [...workflowSteps, ...evidenceSteps]) {
    step.addEventListener("click", () => {
      anchored(step,()=>onWorkspace(step.dataset.workflowStep || step.dataset.evidenceWorkflow, {preserveViewport:step.dataset.navigationRole==='workflow'}));
      if (step.dataset.evidenceAuditTab) onAudit(step.dataset.evidenceAuditTab);
    });
  }
  for (const tab of auditTabs) tab.addEventListener("click", () => anchored(tab,()=>onAudit(tab.dataset.auditTab)));
  for (const tab of moduleTabs) {
    tab.addEventListener("click", () => tab.getAttribute("aria-disabled") === "true"
      ? onLockedModule(tab.dataset.featureId || "advanced")
      : anchored(tab,()=>onModule(tab.dataset.moduleTab)));
  }
  installRovingTablist(workflowSteps.filter((tab) => tab.dataset.navigationRole === "workflow"), (tab) => anchored(tab,()=>onWorkspace(tab.dataset.workflowStep,{preserveViewport:true})));
  for (const group of groupedTablists(auditTabs)) installRovingTablist(group, (tab) => anchored(tab,()=>onAudit(tab.dataset.auditTab)));
  installRovingTablist(moduleTabs, (tab) => tab.click());
  installRovingTablist(explorerTabs, (tab) => onExplorer(tab.dataset.explorerTab));
}

function groupedTablists(tabs) {
  const groups = new Map();
  for (const tab of tabs) {
    const owner = tab.closest('[role="tablist"]');
    if (!owner) continue;
    if (!groups.has(owner)) groups.set(owner, []);
    groups.get(owner).push(tab);
  }
  return [...groups.values()];
}

function installRovingTablist(tabs, activate) {
  for (const tab of tabs) {
    tab.setAttribute("role", "tab");
    const primary={input:'reviewSummaryPanel',findings:'findingsPanel',graph:'graphExplorer',audit:'auditWorkbench',output:'actions'};
    const panelId=primary[tab.dataset.workflowStep] || (tab.dataset.auditTab?'auditWorkbench':null);
    if(panelId&&document.getElementById(panelId))tab.setAttribute('aria-controls',panelId);
    else {
      const key=tab.dataset.moduleTab?'module':tab.dataset.explorerTab?'explorer':null,value=tab.dataset.moduleTab||tab.dataset.explorerTab;
      const panel=key&&document.querySelector(`[data-${key}-panel="${value}"]`);
      if(panel){panel.id||=`${key}-panel-${value}`;tab.setAttribute('aria-controls',panel.id);}
    }
    tab.addEventListener("keydown", (event) => {
      if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
      const available = tabs.filter((item) => !item.hidden && item.getClientRects().length > 0 && !item.disabled && item.getAttribute("aria-disabled") !== "true");
      if (!available.length) return;
      const current = Math.max(0, available.indexOf(tab));
      const next = event.key === "Home" ? 0 : event.key === "End" ? available.length - 1
        : (current + (event.key === "ArrowRight" ? 1 : -1) + available.length) % available.length;
      event.preventDefault();
      available[next].focus();
      activate(available[next]);
    });
  }
}

export function initPinnedSessionOffset({ topbar, sessionAnchor }) {
  const root = document.documentElement;
  const update = () => {
    const stickyHeight = (element) => {
      const position = element ? getComputedStyle(element).position : "static";
      return ["fixed", "sticky"].includes(position)
        ? Math.round(element.getBoundingClientRect().height || 0)
        : 0;
    };
    const topbarH = stickyHeight(topbar);
    const anchorH = stickyHeight(sessionAnchor);
    const staticMobileChrome = window.matchMedia("(max-width: 820px)").matches;
    root.style.setProperty("--session-sticky-top", `${staticMobileChrome ? 0 : topbarH}px`);
    const coverH = staticMobileChrome ? 0 : topbarH + anchorH + 8;
    root.style.setProperty("--sticky-cover-height", `${coverH}px`);
    root.style.scrollPaddingTop = `${coverH}px`;
  };
  update();
  if (window.ResizeObserver) {
    const ro = new ResizeObserver(update);
    if (topbar) ro.observe(topbar);
    if (sessionAnchor) ro.observe(sessionAnchor);
  }
  window.addEventListener("resize", update);
}

export function revealWorkspace(target, isCurrent) {
  const reveal = () => {
    if (!target || target.hidden || !isCurrent()) return;
    const cover = Number.parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--sticky-cover-height')) || 0;
    window.scrollTo({top: Math.max(0, window.scrollY + target.getBoundingClientRect().top - cover - 24), behavior: 'instant'});
  };
  const observer = new ResizeObserver(reveal);
  observer.observe(document.body);
  const start = setTimeout(reveal, 0), stop = setTimeout(() => observer.disconnect(), 1500);
  return () => {observer.disconnect(); clearTimeout(start); clearTimeout(stop);};
}

export function rememberViewport() {
  const node=document.activeElement, top=node.getBoundingClientRect().top, y=scrollY;
  return () => {
    const present=node!==document.body&&node.isConnected&&node.getClientRects().length;
    window.scrollTo({top:present?scrollY+node.getBoundingClientRect().top-top:y,behavior:'instant'});
    if(present)node.focus({preventScroll:true});
    return present;
  };
}
