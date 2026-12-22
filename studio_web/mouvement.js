'use strict';
// Le lecteur ne lit que les valeurs déjà calculées par le simulateur.
const mouvementStudio=(()=>{
  const el=id=>document.getElementById('mv-'+id), panel=document.getElementById('mouvement');
  const controls=panel.querySelectorAll('[data-film]');
  const mint='#75e4ca', blue='#86caff', lilac='#b9acff', gold='#f5cb89';
  const fmt=x=>Math.round(x).toLocaleString('fr-FR');
  const size=x=>x>=2**30?n(x/2**30)+' Gio':n(x/2**20)+' Mio';
  const val=(arr,i)=>arr?.[i]??arr?.at(-1)??0;
  let tracks=[],c,ps,mem,params,key,gen=false,running=false,visible=false,frame=0,last=0;
  let scenes=[],time=0,painted=-1,iteration=0;
  const paged=()=>c.stockage!=='standard';
  const history=()=>+el('history').value||c.contexte;
  const length=()=>!gen&&c.parcours_int4?c.contexte:history()+iteration;
  const cycle=()=>c.cycle_etages||c.cycle_sft_passages!=null;
  const lots=()=>Math.max(1,Math.min(c.refresh,c.pas));
  const reduced=matchMedia('(prefers-reduced-motion: reduce)');
  function book(i){
    const a=c.attention_config,f=val(a.fenetres,i),page=a.page||256;
    const past=f?Math.max(0,Math.floor((length()-1)/page)-Math.ceil(f/page)):0;
    const picked=Math.min(past,val(a.distantes,i));
    return {f,page,past,picked,local:f?Math.min(f,length()):length()};
  }
  function build(){
    scenes=[];
    const add=(i,action,title,body)=>scenes.push({i,action,title,body});
    const pg=paged(),one=!pg&&!gen&&!cycle()&&c.etage_actif>=0;
    const count=pg?lots():1;
    const stop=one?Math.min(c.etage_actif,ps.length-1):ps.length-1;
    if(gen)add(0,'enter',iteration?'Réinjecter le token produit':'Lire le texte initial',
      iteration?'La réponse grandit d’un token. Les clés et valeurs déjà calculées servent à la suite.':'Le modèle traite le prompt et construit ses fiches KV. Le film suit ensuite la dernière position pour prédire le prochain token.');
    else if(c.parcours_int4)add(0,'enter','Découper le dernier palier',
      fmt(c.contexte)+' tokens par séquence, lus par segments de '+fmt(c.parcours_int4.segment)+'. À chaque pas, '+fmt(c.batch)+' séquence(s) avancent ensemble. Le gradient s’arrête au bord du segment, les fiches KV passent au suivant.');
    else add(0,'enter',pg?'Préparer le paquet':'Préparer un lot',
      fmt(count)+' lot(s) × '+fmt(c.batch)+' séquences × '+fmt(c.contexte)+' positions au maximum. Les textes courts réduisent le volume utile.'+(c.streaming?' Les données arrivent en continu.':''));
    for(let i=0;i<=stop;i++){
      const p=ps[i],k=Math.min(p.experts,p.top_k),b=book(i);
      if(!gen&&pg)add(i,'load','Installer E'+i+' dans l’atelier',
        (c.stockage==='ram'?'Les poids compactés attendent en RAM.':'Les poids de cet étage sont lus depuis le disque via la RAM.')+' Le GPU déplie au plus '+c.tranche+' experts ensemble.'+(c.anticiper?' Le prochain transfert peut chevaucher le calcul.':' Le préchargement est désactivé.'));
      if(gen||c.parcours_int4)add(i,'read',(gen?'Consulter le texte à E':'Dernier segment · E')+i,
        fmt(b.local)+' tokens récents accessibles.'+(b.picked?' Le documentaliste rappelle '+b.picked+' page(s) de '+fmt(b.page)+' tokens parmi '+fmt(b.past)+' archives.':' Aucune page distante rappelée ici.')+' La position '+fmt(length()-1)+' devient '+n((length()-1)/(c.attention_config.facteur||1))+' avec RoPE.');
      add(i,'work',k?'Router à E'+i:'Transformer à E'+i,
        (k?'Pour un token, '+k+' spécialistes sur '+p.experts+' par couche'+(c.partage?' et un généraliste partagé':'')+'. '+fmt(k*p.couches)+' consultations spécialisées sur cet étage.':'Le bloc dense traite tous les tokens.')+
        (pg&&!gen?' Le film montre un exemple de sélection. La totalité du lot peut mobiliser bien plus de tranches.':'')+
        (one&&i<stop?' Ce préfixe reste gelé.':''));
      const construction=c.construction_int4;
      if(!gen&&construction&&construction.actif!==i)add(i,'work','E'+i+' · lecture gelée','Les calculs transmettent le texte. Les experts, les poids communs et leur mémoire d’apprentissage restent identiques pendant cette phase.');
      if(!gen&&(!construction||construction.actif===i)&&(!one||i===stop))add(i,'learn','Corriger E'+i,
        (c.checkpointing?'Le moteur recalcule des activations pour économiser de la mémoire. ':'')+
        (pg?'AdamW ajuste les poids communs et Lion les spécialistes. La correction est répétée pour chaque lot du paquet.':'La perte locale guide la mise à jour des poids entraînables. Les gradients ne traversent pas la frontière entre étages.'));
      if(!gen&&construction?.joint&&construction.actif===i)add(i,'learn','Consolider E'+(i-1)+' et E'+i,'En fin de phase, les deux étages peuvent ajuster leurs poids ensemble. Le vocabulaire reste gelé. La paire doit tenir dans le budget mémoire.');
      const early=gen&&el('exit').checked&&i>0&&i<stop&&(!b.f||length()<=b.f);
      if(early||i===stop){
        if(gen)add(i,'out',early?'Sortie anticipée simulée':'Choisir le prochain token',
          (early?'On suppose ici que les critères de sortie sont satisfaits. ':'')+'La tête de sortie attribue des scores aux '+fmt(c.vocab)+' entrées du vocabulaire. Le token choisi rejoint le texte.');
        else add(i,'save',pg?'Terminer le paquet':'Fin de la séquence illustrée',
          pg?(c.stockage==='ram'?'Les poids modifiés restent en RAM. Une copie est sauvegardée en fin de paquet si le délai de '+c.sauvegarde_minutes+' min est écoulé, ainsi qu’à la fin ou à l’arrêt propre.':'Les états des étages sont écrits sur disque et la génération de sauvegarde est validée en fin de paquet.'):
          (cycle()?'Le cycle parcourt les phases d’entraînement. La consolidation dépend du réglage choisi.':'Les poids mis à jour servent au lot suivant. Cette boucle ne représente pas une sauvegarde systématique.'));
        break;
      }
      add(i,'relay','Passer de E'+i+' à E'+(i+1),!gen&&cycle()?'Changement de phase. '+(c.cycle_memes_lots||c.cycle_sft_passages!=null?'Les mêmes lots sont rejoués.':'Les phases peuvent utiliser des lots différents.'):
        'Le service suivant reçoit une représentation de largeur '+fmt(c.width)+'. '+(pg&&!gen?'Les relais du paquet transitent par la RAM.':'Les poids des spécialistes restent dans leur propre étage.'));
    }
    painted=-1;
  }
  const rect=(x,y,w,h,fill,r=6,stroke='none')=>`<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${r}" fill="${fill}" stroke="${stroke}"/>`;
  // Chaque plan a son propre trajet. La tête lumineuse suit le même temps que le curseur.
  function draw(idx){
    const {i,action,title,body}=scenes[idx],p=ps[i],b=book(i),pg=paged();
    const k=Math.min(p.top_k,p.experts),a=c.attention_config;
    const heads=c.width>=256&&c.width%64===0?c.width/64:4,kv=a.kv_heads||heads;
    const chunk=Math.min(p.experts,Math.max(1,c.tranche||1));
    const chunkBytes=chunk*Math.ceil(p.wExpert/128)*(c.precision_experts==='bf16'?512:136);
    const hue=({learn:gold,read:lilac,save:gold,load:blue})[action]||mint;
    const text=(x,y,s,color='#e6f4ff',font=19)=>`<text x="${x}" y="${y}" text-anchor="middle" style="fill:${color};font:600 ${font}px system-ui">${esc(String(s))}</text>`;
    const circle=(x,y,r,color)=>`<circle cx="${x}" cy="${y}" r="${r}" fill="${color}"/>`;
    let svg=`<defs>
      <pattern id="mv-grid" width="22" height="22" patternUnits="userSpaceOnUse"><circle cx="2" cy="2" r="1" fill="#375079" opacity=".48"/></pattern>
      <filter id="mv-glow" x="-150%" y="-150%" width="400%" height="400%"><feGaussianBlur stdDeviation="5"/></filter>
      <radialGradient id="mv-aura"><stop stop-color="${hue}" stop-opacity=".12"/><stop offset="1" stop-color="${hue}" stop-opacity="0"/></radialGradient>
      </defs><rect width="720" height="310" fill="url(#mv-grid)"/><ellipse cx="360" cy="155" rx="340" ry="155" fill="url(#mv-aura)"/>`;
    const line=(d,color=hue,width=2)=>`<path d="${d}" stroke="${color}" stroke-width="${width}" fill="none" stroke-linecap="round"/>`;
    const station=(x,name,sub,col=hue)=>{
      svg+=rect(x-89,93,178,124,'#0c182b',18,col)+text(x,130,name,col,21)+text(x,190,sub,'#d7e5ff',16);
      for(let j=0;j<7;j++)svg+=rect(x-55+j*16,147,12,16,j<5?col:'#2c415f',3);
    };
    let path='M211 155 H509',legend='',caption='',payload='lot',branches=[];
    if(action==='enter'){
      station(120,gen?(iteration?'Réponse':'Texte'):'Corpus',gen?fmt(length())+' tokens':fmt(c.batch)+' textes / lot',blue);
      station(600,gen?'Mémoire KV':pg?'Paquet':'Lot',gen?kv+' têtes KV':pg?lots()+' lots':fmt(c.batch)+' textes');
      payload=gen?'token':'lot';
      caption=gen?'Les mots deviennent des fiches de mémoire':pg?'Les lots se rassemblent avant de partir vers E0':'Les textes sont découpés en tokens';
      legend=gen?'Le point vert suit une position du texte.':'Chaque carte verte représente un lot de textes.';
    }else if(action==='load'){
      station(120,'RAM',(c.precision_experts||'int4').toUpperCase());station(600,'GPU',chunk+' experts max.');
      payload='tranche';
      caption='Une tranche à la fois entre dans le GPU';
      legend='Bleu · poids et mémoire Lion, jusqu’à '+size(chunkBytes)+' par tranche. Cache GPU de '+fmt(c.cache_mio)+' Mio.';
      svg+=text(360,111,c.anticiper?'Préchargement actif':'À la demande',blue,16);
    }else if(action==='work'){
      const total=Math.min(128,p.experts),cols=Math.min(16,Math.max(1,Math.ceil(Math.sqrt(total*2))));
      const rows=Math.ceil(total/cols),dx=Math.min(34,324/cols),dy=Math.min(34,148/Math.max(1,rows));
      const selected=new Set(Array.from({length:k},(_,j)=>(Math.floor(j*p.experts/k)+iteration+i)%p.experts));
      path='M65 155 H163';payload='token';
      svg+=text(105,119,'Routeur',mint,19)+circle(65,155,8,mint)+text(621,119,'Résultat',mint,19)+circle(650,155,8,mint);
      if(total){
        for(let j=0;j<total;j++){
          const x=360+(j%cols-(cols-1)/2)*dx,y=153+(Math.floor(j/cols)-(rows-1)/2)*dy;
          let hit=false;
          for(let q=Math.floor(j*p.experts/total);q<Math.floor((j+1)*p.experts/total);q++)if(selected.has(q))hit=true;
          if(hit)branches.push('M163 155 C195 155 190 '+y+' '+x+' '+y+' S525 155 555 155 H650');
          svg+=circle(x,y,Math.min(7,dy*.35),hit?mint:'#334860');
        }
        if(c.partage){
          branches.push('M163 155 Q210 245 360 245 T555 155 H650');
          svg+=rect(350,235,20,20,lilac,5)+text(360,280,'Généraliste · '+fmt(p.q),lilac,16);
        }
        caption=k+' spécialistes choisis sur '+p.experts+' pour ce token';
        legend='Vert · spécialistes consultés. Gris · au repos pour ce token.'+(c.partage?' Violet · généraliste toujours consulté.':'')+(p.experts>128?' Une pastille regroupe plusieurs spécialistes.':'');
      }else{
        caption='Tous les tokens traversent le même réseau';
        svg+=rect(243,113,234,84,'#122c3d',16,mint)+text(360,146,'Bloc dense');
        branches=['M163 155 H650'];legend='Le chemin est identique pour tous les tokens.';
      }
      for(const d of branches)svg+=line(d,'#75e4ca55',1.4);
    }else if(action==='read'){
      caption=fmt(b.local)+' tokens récents · '+fmt(b.picked*b.page)+' rappelés';
      const span=610,frac=b.local/length(),start=665-span*frac;
      svg+=text(104,100,'Début','#9ab0d4',17)+text(608,100,'Maintenant',mint,17)+rect(55,114,610,44,'#263851',7)+rect(Math.min(660,start),114,Math.max(5,span*frac),44,mint,5);
      const samples=Math.min(12,b.picked);
      for(let j=0;j<samples;j++){
        const x=55+span*Math.floor((j+.5)*b.past/samples)*b.page/length();
        svg+=rect(x,114,Math.max(4,span*b.page/length()),44,lilac,3);
        branches.push('M'+x+' 158 Q'+x+' 215 360 225');
      }
      path='M'+Math.min(660,start+span*frac/2)+' 158 Q620 210 360 225';
      for(const d of branches)svg+=line(d,lilac,1);
      svg+=text(360,260,'Attention de E'+i,'#e5eaff',20);
      payload='fiche';legend='Vert · texte récent. Violet · exemples de pages rappelées. Gris · hors lecture. Les petits passages sont agrandis.';
    }else if(action==='learn'){
      station(600,'Erreur','Perte locale');station(120,'Poids',pg?'AdamW + Lion':c.moteur);
      path='M509 155 H211';payload='correction';caption='La correction repart vers les poids de E'+i;
      legend='Or · gradient local. La correction reste dans cet étage.';
    }else if(action==='relay'){
      station(120,'E'+i,p.couches+' couches');station(600,'E'+(i+1),ps[i+1].couches+' couches');
      caption=!gen&&cycle()?'La phase suivante commence':'E'+i+' transmet le résultat à E'+(i+1);
      payload=!gen&&pg?'relais':'token';
      legend=!gen&&pg?'Le paquet voyage sous forme de représentations conservées en RAM.':'Les représentations circulent entre étages, les experts restent à leur poste.';
    }else if(action==='out'){
      station(120,'E'+i,fmt(c.vocab)+' scores');station(600,'Texte','+ 1 token');
      path='M211 155 H509';payload='token';caption='Le token choisi rejoint la réponse';
      legend='Le prochain tour recommence à E0 avec le texte enrichi.';
    }else{
      const disk=pg&&c.stockage==='disque';
      station(120,'E'+i,'Poids corrigés');station(600,disk?'Disque':pg?'RAM':'Modèle',disk?'Sauvegarde':pg?'État courant':'Poids à jour');
      payload='poids';caption=disk?'Le paquet terminé est sauvegardé':'Les corrections sont conservées';
      legend=pg&&!disk?'La copie sur disque attend l’échéance de '+c.sauvegarde_minutes+' min ou un arrêt propre.':'Or · paramètres après apprentissage.';
    }
    svg+=text(360,44,caption,hue,21);
    svg+=line(path,hue+'44',6)+line(path,hue,1.5);
    if(!['read','work'].includes(action))svg+=text(360,197,payload,hue,17);
    const motion=(d,color,card=false)=>'<g class="mv-motion"><path d="'+d+'" fill="none" stroke="none"/><g>'+
      '<circle r="15" fill="'+color+'" filter="url(#mv-glow)" opacity=".72"/>'+
      (card?rect(-13,-10,26,20,color,5)+rect(-7,-4,14,2,'#0f2030')+rect(-7,1,9,2,'#0f2030'):circle(0,0,6,color)+circle(0,0,3,'white'))+'</g></g>';
    svg+=motion(path,action==='read'?mint:hue,!['token','fiche'].includes(payload));
    branches.forEach((d,j)=>svg+=motion(d,action==='read'||(action==='work'&&c.partage&&k&&j===branches.length-1)?lilac:mint));
    el('scene').innerHTML='<svg viewBox="0 0 720 310" role="img" aria-label="'+esc(caption)+'">'+svg+'</svg>';
    el('legend').textContent=legend;
    tracks=Array.from(el('scene').querySelectorAll('.mv-motion'),g=>({path:g.firstElementChild,node:g.lastElementChild,len:g.firstElementChild.getTotalLength()}));
    el('story').innerHTML='<b>'+ (idx+1)+' / '+scenes.length+' · '+esc(title)+'</b>'+esc(body);
    for(const button of el('stages').children){
      button.disabled=!scenes.some(s=>s.i===+button.dataset.stage);
      button.setAttribute('aria-pressed',String(+button.dataset.stage===i));
    }
    const facts=gen?[
      ['Têtes · requête / KV',heads+' / '+kv],['Fenêtre · E'+i,b.f?fmt(b.f):'Complète'],['Pages anciennes',fmt(b.past)+' disponibles'],['Page',fmt(b.page)+' tokens'],
      ['KV intégral BF16¹',size(4*length()*c.width*kv/heads*c.layers)],['RoPE · base / facteur',fmt(val(a.bases,i)||10000)+' / '+n(a.facteur||1)]
    ]:[
      ['Modèle',fmt(params)+' poids'],['Actifs · E'+i,fmt(p.actifs)+'/token'],[c.device==='cpu'?'Mémoire estimée':'Pic VRAM estimé',size(mem.vram)],
      ['Relais en RAM',size(mem.relaisRam||0)],['Positions / lot',fmt(c.batch*Math.min(c.contexte,c.parcours_int4?.segment??c.contexte))+' max.'],['Programme',fmt(c.pas)+' pas'],
      ['Calcul',c.kernels.mode],['Recalcul',c.checkpointing?'Activé':'Désactivé'],
      ...(pg?[['Tranche',c.tranche+' experts max.'],['Cache GPU',c.cache_mio+' Mio'],['Préchargement',c.anticiper?'Oui':'Non'],['Sauvegarde',c.stockage==='ram'?c.sauvegarde_minutes+' min¹':'Par paquet']]:[])];
    el('facts').innerHTML=facts.map(([name,v])=>'<div>'+esc(name)+'<b>'+esc(String(v))+'</b></div>').join('');
    el('note').textContent=gen?(pg?'Inférence paginée · seuls les spécialistes sélectionnés sont dépliés. ':'')+(history()>c.contexte?'Historique au-delà du contexte configuré. ':'')+'¹ KV intégral pour une séquence, sans fenêtre ni compression.':
      (pg?'Un paquet traverse les étages dans l’ordre. '+(c.stockage==='ram'?'¹ À la fin du paquet si le délai est écoulé.':''):cycle()?'Vue simplifiée du cycle, une phase par étage.':'Vue logique d’un lot, sans reproduire le parallélisme.')+(p.experts>128?' Les cases regroupent plusieurs experts.':'');
  }
  function render(){
    if(!panel.open||!scenes.length)return;
    const idx=Math.min(scenes.length-1,Math.floor(time));
    if(painted!==idx){draw(idx);painted=idx;}
    const progress=Math.min(1,(time-idx)*1.15);
    const fan=scenes[idx].action==='work';
    tracks.forEach(({path,node,len},j)=>{
      const t=fan?(j===0?progress/.27:(progress-.27)/.73):progress;
      node.style.visibility=t<0||t>1?'hidden':'visible';
      const point=path.getPointAtLength(Math.min(1,Math.max(0,t))*len);
      node.setAttribute('transform','translate('+point.x+' '+point.y+')');
    });
    el('time').value=Math.round(time/scenes.length*1000);
  }
  function tick(now){
    frame=0;
    if(!running||!visible||!panel.open||document.hidden||!scenes.length)return;
    if(last)time+=Math.min(100,now-last)*Number(el('speed').value)/4200;
    last=now;
    if(time>=scenes.length){
      iteration++;
      time=0;
      build();
    }
    render();
    frame=requestAnimationFrame(tick);
  }
  function sync(){
    cancelAnimationFrame(frame);last=0;
    el('play').textContent=running?'Pause':'Lecture';
    if(running&&visible&&panel.open&&!document.hidden)frame=requestAnimationFrame(tick);
  }
  function reset(){
    if(!ps?.length)return;
    time=iteration=0;
    build();
    el('options').hidden=!gen;
    el('exit-label').hidden=ps.length<3;
    el('stages').innerHTML=ps.map((p,i)=>'<button type="button" data-stage="'+i+'" '+(scenes.some(s=>s.i===i)?'':'disabled')+'>E'+i+' · '+p.couches+'L</button>').join('');
    render();sync();
  }
  panel.addEventListener('toggle',()=>{
    running=panel.open&&!reduced.matches;
    if(panel.open)reset();else sync();
  });
  new IntersectionObserver(([entry])=>{visible=entry.isIntersecting;sync();}).observe(panel);
  document.addEventListener('visibilitychange',sync);
  for(const button of controls)button.onclick=()=>{
    gen=button.dataset.film==='gen';
    for(const b of controls)b.setAttribute('aria-pressed',String(b===button));
    reset();
  };
  el('play').onclick=()=>{running=!running;sync();};
  el('reset').onclick=reset;
  function seek(t){running=false;time=t;render();sync();}
  el('stages').onclick=e=>{
    const idx=scenes.findIndex(s=>s.i===Number(e.target.dataset.stage));
    if(idx>=0)seek(idx);
  };
  el('step').onclick=()=>{
    if(Math.floor(time)+1>=scenes.length){iteration++;build();seek(0);}
    else seek(Math.floor(time)+1);
  };
  el('time').oninput=()=>seek(Math.min(scenes.length-.001,scenes.length*Number(el('time').value)/1000));
  el('history').onchange=el('exit').onchange=reset;
  for(const type of ['input','change'])panel.addEventListener(type,e=>e.stopPropagation());
  return (config,profiles,memory,total)=>{
    const signature=JSON.stringify([profiles,total,memory.vram,memory.relaisRam,config.attention_config,config.parcours_int4,config.construction_int4,
      ...['width','vocab','batch','contexte','pas','refresh','tranche','cache_mio','precision_experts','stockage','anticiper','sauvegarde_minutes','device','workers','etage_actif','cycle_etages','cycle_sft_passages','cycle_memes_lots','checkpointing','streaming','offload','moteur','kernels','partage'].map(k=>config[k])]);
    if(signature===key)return;
    key=signature;c=config;ps=profiles;mem=memory;params=total;
    if(panel.open)reset();
  };
})();
