// Multiple workspaces can own unsaved evidence without removing each other's guard.
const owners=new Set();
const guard=event=>{event.preventDefault();event.returnValue='';};
export function protectNavigation(owner,active){
 if(active)owners.add(owner);else owners.delete(owner);
 if(typeof window!=='undefined')window[owners.size?'addEventListener':'removeEventListener']('beforeunload',guard);
}
