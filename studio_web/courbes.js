'use strict';
// Anciens journaux : le même champ désignait deux mesures incompatibles.
function releverPertes(r,int4){
  const pages=int4||['ram','disque'].includes(r.stockage)||Array.isArray(r.perte_temoin);
  const bpb=(pages?r.validation_bpb_etages:r.pertes_etages)||[];
  const train=r.entrainement_nats||(pages?r.pertes_etages:[])||[];
  const validation=r.perte_temoin||(!pages&&r.validation_tokens>0&&r.validation_octets>0?
    bpb.map(v=>Number.isFinite(v)?v*Math.LN2*r.validation_octets/r.validation_tokens:null):[]);
  return {step:r.step,tokens:r.tokens,phase:r.debut_phase,train,validation,bpb};
}
function moyenneMobile(points,taille){
  let somme=0;
  return points.map(([x,v],i)=>{
    somme+=v;
    if(i>=taille)somme-=points[i-taille][1];
    return [x,somme/Math.min(i+1,taille),v];
  });
}
function bilanPente(points){
  if(points.length<20)return null;
  const moyenne=p=>p.reduce((s,v)=>s+v,0)/p.length;
  const avant=moyenne(points.slice(-20,-10)),apres=moyenne(points.slice(-10));
  if(!(avant>0))return null;
  return {avant,apres,gain:100*(avant-apres)/avant};
}
function tranchesTokens(points){
  const tranches=new Map();
  for(const [tokens,valeur] of points){
    if(!(tokens>0&&Number.isFinite(tokens)&&Number.isFinite(valeur)))continue;
    const fin=Math.ceil(tokens/1e8)*100;
    const b=tranches.get(fin)||{fin,total:0,n:0};
    b.total+=valeur;b.n++;tranches.set(fin,b);
  }
  return [...tranches.values()];
}
function resumePertes(lignes,etage,cle,t,nombre,unite){
  const points=lignes.filter(r=>Number.isFinite(r[cle][etage]));
  const zone=$('pente');
  if(!points.length){zone.textContent=t('Aucune validation disponible pour cette mesure.','No validation available for this metric.');return;}
  const pente=bilanPente(points.map(r=>r[cle][etage]));
  const titre=t('Validation · étage ','Validation · stage ')+etage+' · '+nombre(points.at(-1)[cle][etage])+' '+unite;
  let diagnostic=t('Il faut 20 validations pour estimer la tendance.','Trend estimates need 20 validation readings.');
  if(pente){
    diagnostic=(pente.gain>=1?t('La perte diminue','Loss is falling'):pente.gain<=-1?t('La perte augmente','Loss is rising'):t('Palier possible','Possible plateau'))+
      ' · '+nombre(pente.avant)+' → '+nombre(pente.apres)+' ('+nombre(-pente.gain)+' %).';
  }
  const groupes=tranchesTokens(points.map(r=>[r.tokens,r[cle][etage]]));
  const aide=t('On compare les 10 dernières validations aux 10 précédentes. Moins de 1 % de variation suggère un palier. Confirme sur plusieurs périodes et teste la génération avant de changer de stratégie.','We compare the last 10 validations with the previous 10. A change below 1% in either direction suggests a plateau. Check several periods and test generation before changing strategy.');
  const lignesTable=groupes.map(({fin,total,n})=>'<tr><td>'+nombre(fin-100)+'–'+nombre(fin)+' M'+(fin*1e6>points.at(-1).tokens?t(' · en cours',' · in progress'):'')+'</td><td>'+nombre(total/n)+'</td><td>'+nombre(n)+'</td></tr>').join('');
  zone.innerHTML='<b>'+esc(titre)+'</b><p>'+esc(diagnostic)+'</p><small>'+esc(aide)+'</small>'+
    (lignesTable?'<div class="table-pente"><table><thead><tr><th>Tokens</th><th>'+t('Moyenne','Mean')+' · '+unite+'</th><th>'+t('Relevés','Readings')+'</th></tr></thead><tbody>'+lignesTable+'</tbody></table></div>':'');
}
function tracer(histo,int4=false){
  const t=trMateriel,lang=document.documentElement.lang;
  const nombre=v=>v.toLocaleString(lang,{maximumFractionDigits:4});
  const axe=$('chart-axe').value,parPhase=axe==='phase',cycle=$('chart-cycle');
  const zoom=$('zoom-pertes').value,fenetre=+$('lissage-pertes').value;
  const type=$('unite-pertes').value;
  const signature=JSON.stringify([lang,int4,axe,cycle.value,zoom,fenetre,type,[...masques],histo.length,histo.at(-1)?.step,histo.at(-1)?.pertes_etages,histo.at(-1)?.perte_temoin]);
  if(signature===graphiqueSignature)return;
  graphiqueSignature=signature;
  $('chart-detail').textContent='';
  const labels={
    'titre-pertes':t('Apprentissage et validation','Training and validation'),
    'lbl-unite':t('Mesure','Metric'),'lbl-zoom':t('Période','Range'),'lbl-lissage':t('Moyenne glissante','Moving average'),
    'auto-pertes':t('Automatique','Automatic'),'bpb-pertes':t('Validation · bits par octet','Validation · bits per byte'),
    'recent-pertes':t('Zoom auto · fin du run','Auto zoom · recent steps'),'tout-pertes':t('Tout le parcours','Full history'),
    'brut-pertes':t('Sans lissage','Raw'),'court-pertes':t('5 relevés','5 readings'),'long-pertes':t('20 relevés','20 readings')
  };
  for(const [id,txt] of Object.entries(labels))texteSiChange($(id),txt);
  let rows=histo.filter(r=>Array.isArray(r.pertes_etages)&&r.pertes_etages.some(Number.isFinite));
  $('chart-cycle-label').hidden=$('chart-phase-info').hidden=!parPhase;
  if(parPhase){
    const cycles=cyclesMesures(rows),choix=cycle.value;
    htmlSiChange(cycle,'<option value="">'+t('Dernier cycle','Latest cycle')+'</option>'+cycles.map((phases,i)=>
      '<option value="'+i+'">Cycle '+(i+1)+' · '+t('pas ','step ')+nombre(phases[0].debut)+'</option>').join(''));
    cycle.value=cycles[Number(choix)]?choix:'';
    const phases=cycle.value===''?cycles.at(-1):cycles[Number(cycle.value)];
    rows=(phases||[]).flatMap(p=>p.lignes.map(m=>({...m,debut_phase:p.debut})));
  }
  const mesures=rows.map(r=>releverPertes(r,int4));
  const bpb=type==='bpb'||type==='auto'&&!mesures.some(r=>r.train.some(Number.isFinite)||r.validation.some(Number.isFinite))&&!int4;
  const cle=bpb?'bpb':'validation',unite=bpb?'BPB':'nats/token';
  $('chart').setAttribute('aria-label',labels['titre-pertes']+' · '+unite);
  const aide=bpb?t('Le BPB mesure le coût de prédiction d’un octet de validation. Plus bas est meilleur. Compare sur les mêmes textes.','BPB measures the prediction cost per validation byte. Lower is better. Compare on the same texts.'):
    t('Les pointillés montrent l’erreur sur les lots appris. Le trait plein mesure l’erreur sur des textes réservés. Si seule la première baisse, surveille la mémorisation. Compare les nats par token avec le même tokenizer.','Dashed lines show error on training batches. Solid lines show error on held-out texts. If only training loss falls, watch for memorization. Compare nats per token using the same tokenizer.');
  $('aide-pertes').textContent=aide+(int4?t(' Le témoin INT4 est un seul lot fixe. Les anciens journaux sans nombre d’octets ne permettent pas de calculer son BPB.',' INT4 uses one fixed validation batch. Older logs without byte counts cannot supply BPB.'):'')+
    t(' Le lissage et le zoom changent uniquement le dessin. La tendance et les tranches de 100 M utilisent les validations brutes disponibles.',' Smoothing and zoom only affect the chart. Trends and 100M-token ranges use the available raw validation readings.');
  const axes=mesures.reduce((n,r)=>Math.max(n,r.train.length,r.validation.length,r.bpb.length),0);
  const x=r=>parPhase?r.step-(r.phase||0):r.step;
  const fin=mesures.reduce((v,r)=>Math.max(v,x(r)),0);
  const debut=parPhase?0:mesures[0]?.step||0;
  const seuil=zoom==='auto'&&fin-debut>5000?fin-Math.max(5000,Math.ceil((fin-debut)*.2)):debut;
  const series=[];
  $('legende').replaceChildren();
  let dernier=-1,bas=Infinity,haut=-Infinity;
  for(let i=0;i<axes;i++){
    const couleur=palettes[i%palettes.length],bouton=document.createElement('button');
    bouton.textContent='E'+i;bouton.style.color=couleur;bouton.setAttribute('aria-pressed',String(!masques.has(i)));
    bouton.onclick=()=>{if(masques.has(i))masques.delete(i);else masques.add(i);tracer(histo,int4);};
    $('legende').append(bouton);
    if(masques.has(i))continue;
    if(mesures.some(r=>Number.isFinite(r[cle][i])))dernier=i;
    for(const k of bpb?['bpb']:['train','validation']){
      const points=moyenneMobile(mesures.filter(r=>Number.isFinite(r[k][i])).map(r=>[x(r),r[k][i]]),fenetre).filter(p=>p[0]>=seuil);
      if(!points.length)continue;
      for(const [,v] of points){bas=Math.min(bas,v);haut=Math.max(haut,v);}
      series.push({points,couleur,i,train:k==='train'});
    }
  }
  resumePertes(mesures,dernier,cle,t,nombre,unite);
  $('cle-pertes').textContent=unite+' · '+(bpb?'Validation':[
    series.some(s=>s.train)?t('┄ Entraînement','┄ Training'):'',
    series.some(s=>!s.train)?'━ Validation':''].filter(Boolean).join('   '));
  if(!series.length){
    const vide=parPhase&&!rows.length?t('Aucune phase séquentielle','No sequential phase'):
      bpb&&int4?t('BPB indisponible sur cette période','BPB unavailable in this range'):t('Aucune mesure visible','No visible readings');
    $('chart').innerHTML='<text x="54" y="130" fill="#a1adba">'+vide+'</text>';return;
  }
  const marge=Math.max((haut-bas)*.05,.0001);haut+=marge;bas-=marge;
  const X=s=>72+620*(s-seuil)/Math.max(1,fin-seuil),Y=v=>227-205*(v-bas)/(haut-bas);
  let svg='';
  for(let j=0;j<5;j++){
    const y=22+51.25*j;
    svg+='<line x1="72" x2="692" y1="'+y+'" y2="'+y+'" stroke="#354250"/><text x="5" y="'+(y+4)+'" fill="#a1adba" font-size="12">'+nombre(haut-(haut-bas)*j/4)+'</text>';
  }
  for(const {points,couleur,i,train} of series){
    // Garder les extrêmes de chaque colonne, même sur les runs très longs.
    const courbe=[];
    for(let a=0;a<points.length;){
      let b=a+1,lo=a,hi=a;
      while(b<points.length&&Math.floor(X(points[b][0]))===Math.floor(X(points[a][0]))){
        if(points[b][1]<points[lo][1])lo=b;
        if(points[b][1]>points[hi][1])hi=b;
        b++;
      }
      for(const j of new Set([a,Math.min(lo,hi),Math.max(lo,hi),b-1]))courbe.push(points[j]);
      a=b;
    }
    svg+='<polyline fill="none" stroke="'+couleur+'" '+(train?'stroke-dasharray="5 4" opacity=".72"':'')+' stroke-width="2" points="'+courbe.map(([s,v])=>X(s)+','+Y(v)).join(' ')+'"/>';
    const info=([s,v,brut])=>(train?t('Entraînement','Training'):'Validation')+' · E'+i+' · '+t('pas ','step ')+nombre(s)+' · '+nombre(brut)+' '+unite+(fenetre>1?t(' · moyenne ',' · mean ')+nombre(v):'');
    for(let j=0;j<points.length;j++){
      if(j%Math.ceil(points.length/100)&&j!==points.length-1)continue;
      const p=points[j];
      svg+='<circle tabindex="0" data-info="'+esc(info(p))+'" cx="'+X(p[0])+'" cy="'+Y(p[1])+'" r="'+(train?2:3)+'" fill="'+couleur+'"/>';
    }
    $('chart-detail').textContent=info(points.at(-1));
  }
  const pas=t(' pas',' steps');
  $('chart').innerHTML=svg+'<text x="72" y="258" fill="#a1adba" font-size="12">'+nombre(seuil)+pas+'</text><text x="692" y="258" fill="#a1adba" font-size="12" text-anchor="end">'+nombre(fin)+pas+'</text>';
  $('chart').querySelectorAll('circle').forEach(p=>{p.onmouseenter=p.onfocus=()=>texteSiChange($('chart-detail'),p.dataset.info);});
}
