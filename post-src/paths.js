(() => {
  const data = DRIFT_DATA;
  const host = document.getElementById("drift-view");
  const days = [2,4,6,8,10];
  let index = 4;
  host.innerHTML = '<div class="switches" role="group" aria-label="Forecast day"><label class="path-toggle"><input type="checkbox" checked>Show simulations</label></div><div class="drift-result"><div class="drift-maps" aria-live="polite"></div><div class="drift-key"><span><i></i>Observed track</span><span><i class="forecast"></i>Forecast pins</span><span><i class="error"></i>Miss distance</span></div></div>';
  const controls = host.firstElementChild;
  const toggle = controls.querySelector("input");
  const maps = host.querySelector(".drift-maps");
  const buttons = days.map((day,i) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "btn";
    button.textContent = "Day " + day;
    button.onclick = () => { index = i; render(); };
    controls.insertBefore(button,controls.lastElementChild);
    return button;
  });
  function panel(name,color) {
    const model = data[name.toLowerCase()];
    const day = days[index];
    const n = day*4;
    const show = toggle.checked;
    const [scale,left,top,unit] = show
      ? [[5.6,134,125,10],[2.7,170,121,20],[1.8,202,139,25],[1.26,233,171,50],[1.06,249,164,50]][index]
      : [[9,161,115,10],[5.4,179,84,10],[3.6,238,105,20],[2.45,260,128,25],[1.75,275,148,50]][index];
    const x = value => left + value*scale;
    const y = value => top - value*scale;
    const point = p => x(p[0]).toFixed(2)+","+y(p[1]).toFixed(2);
    const line = (track,ink,width,style="") => '<polyline points="'+[point([0,0]),...track.map(point)].join(" ")+'" fill="none" stroke="'+ink+'" stroke-width="'+width+'" stroke-linecap="round" stroke-linejoin="round" '+style+'/>';
    const dot = (p,r,fill) => '<circle cx="'+x(p[0])+'" cy="'+y(p[1])+'" r="'+r+'" fill="'+fill+'" stroke="white" stroke-width="1.4"/>';
    const actual = data.actual.slice(0,n);
    const pins = model.pins.slice(0,index+1);
    const miss = model.errors[index].toFixed(2)+" km off";
    let chart = "";
    for(let k=-10*unit;k<=10*unit;k+=unit) {
      chart += '<path d="M'+x(k)+' 0v320 M0 '+y(k)+'h340" stroke="#e0e8ef" fill="none"/>';
    }
    if(show) for(const path of model.paths) chart += line(path.slice(0,n),color,1.1,'opacity="'+(name==="Astra" ? .29 : .18)+'"');
    chart += line(actual,"white",4.6)+line(actual,"#202932",2.5);
    chart += line(pins,"white",3.6)+line(pins,color,2.1,'stroke-dasharray="5 4"');
    chart += '<path d="M'+point(actual.at(-1))+'L'+point(pins.at(-1))+'" stroke="#333f4d" stroke-width="1.8" stroke-dasharray="1 3" stroke-linecap="round"/>';
    chart += dot([0,0],3.7,"#202932")+dot(actual.at(-1),4.9,"#202932");
    pins.forEach((p,i) => chart += dot(p,i===index ? 5.6 : 3.2,color));
    chart += '<g stroke="#f6f9fb" stroke-width="4" paint-order="stroke"><text x="'+x(0)+'" y="'+(y(0)-13)+'" text-anchor="middle">Start</text><text x="18" y="299">'+unit+' km</text><text x="317" y="23" text-anchor="middle">N</text></g>';
    chart += '<path d="M18 303v4h'+(scale*unit)+'v-4 M317 29v15 M313 34l4 -5 4 5" fill="none" stroke="#435361" stroke-width="1.5"/>';
    return '<section><div class="drift-head"><strong style="color:'+color+'">'+name+'</strong><span>Day '+day+' · '+miss+'</span></div><svg viewBox="0 0 340 320" role="img" aria-label="'+name+' drift from SPOT-1249’s last fix. Day '+day+', '+miss+'.">'+chart+'</svg></section>';
  }
  function render() {
    buttons.forEach((button,i) => button.setAttribute("aria-pressed",String(i===index)));
    maps.innerHTML = panel("Astra","#006fb4")+panel("Opus","#cc462f");
  }
  toggle.onchange = render;
  render();
})();
