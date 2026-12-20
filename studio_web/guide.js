'use strict';
// Le formulaire Studio reste l'unique source des paramètres envoyés au moteur.
function creerAssistantGuide(){
  const f=form.elements, paliers=[512,2048,8192,32768,131072,524288,1048576];
  const usages=['Essai rapide','Conversation','Article complet','Rapport ou code','Livre','Collection','Recherche · expérimental'];
  const titres=['Rapide','Équilibrée','Capacité locale'];
  const noms={largeurs_experts:'Largeur des spécialistes',largeurs_partages:'Largeur partagée',vocab:'Vocabulaire',width:'Largeur',layers:'Couches',etages:'Étages',experts:'Experts',top_k:'Top-K',batch:'Batch',contexte:'Contexte',moteur:'Optimiseur',lr:'Taux d’apprentissage',kv_heads:'Têtes KV',fenetres:'Fenêtres',distantes:'Pages distantes',page:'Taille des pages',bits:'Cache KV',facteur:'Interpolation',bases:'Bases RoPE',checkpointing:'Recalcul',kernels:'Kernels'};
  const attention=['kv_heads','fenetres','distantes','page','bits','facteur','bases'];
  const verrous=new Set(), mesures=new Map(), rappels=new Map();
  let cible=512, avant=null, dernier=null, propositions=[], enCours=false, choix='', enAttente=false;
  const btn=(id,t,classe='subtle')=>'<button type="button" class="'+classe+'" id="'+id+'">'+t+'</button>';
  const cases=(mots)=>mots.map((mot,i)=>'<button type="button" data-cible="'+paliers[i]+'" aria-pressed="'+(i===0)+'"><b>'+n(paliers[i])+'</b><small>'+mot+'</small></button>').join('');
  let memoireSonde=null;
  const gpu=c=>(memoireSonde||telemetrie?.ressources)?.gpu?.find(g=>c.device==='cuda:'+g.index);
  const tetes=d=>d>=256&&d%64===0?d/64:4;
  const valeur=(a,i)=>a?.[i]??a?.at(-1)??0;
  const signature=c=>JSON.stringify([c.stockage,c.tranche,c.cache_mio,c.mode,c.base,c.device,c.seed,c.vocab,c.partage,c.porte_contexte,c.adam8bit,c.liberer,
    ...Object.entries(valeursAttention).map(([k,v])=>c.attention_config[k]??v),c.kernels,c.largeurs_experts,c.largeurs_partages,c.couches_etages,c.experts_etages,c.top_k_etages,
    c.layers,c.width,c.etages,c.experts,c.top_k,c.batch,c.contexte,c.moteur,c.checkpointing]);
  const confirmations=new Set();
  const cleBase=b=>JSON.stringify([b?.id,b?.pas,b?.config.contexte]);
  const exige=c=>c.extension&&$('g-condition').checked;
  function verifier(c){
    if(enCours)return 'Attends la fin du test matériel avant de lancer un entraînement.';
    if(!exige(c))return '';
    const cle=cleBase(catalog.find(b=>b.id===c.base));
    if(!confirmations.has(cle)||!$('g-court').checked||!$('g-fr').checked)return 'Tu as demandé un contrôle avant extension. Vérifie le rappel et les textes courts dans le comparateur du modèle.';
    return '';
  }
  const cartes=(liste)=>'<div class="g-cartes">'+liste.map(([a,b])=>'<div><small>'+esc(a)+'</small><strong>'+esc(b)+'</strong></div>').join('')+'</div>';
  $('guide-modele').ontoggle=()=>{if($('guide-modele').open)estimer();};
  $('usages').innerHTML=cases(usages);
  $('g-condition').onchange=estimer;
  $('g-court').onchange=estimer;
  $('g-fr').onchange=estimer;
  $('compromis').innerHTML='<div class="g-sliders">'+['Vitesse de lecture|Couverture du texte','Moins de mémoire|Plus de précision'].map((t,i)=>{
    const [a,b]=t.split('|');return '<label><span>'+a+'<em>'+b+'</em></span><input id="g-reglage-'+i+'" aria-label="'+a+' ou '+b+'" type="range" min="0" max="2" value="1"></label>';
  }).join('')+'</div><p id="g-explication" class="hint"></p>';
  $('conseiller').innerHTML='<div id="g-propositions"></div><p id="g-sonde" role="status" class="hint"></p>';
  $('pedagogie').innerHTML='<details id="g-cours"><summary>Comprendre le contexte en images</summary><div id="g-figures"></div></details>';
  $('verrous').innerHTML='<details><summary id="g-nb-verrous">Réglages à conserver</summary><p class="hint">Les propositions respectent les valeurs verrouillées. Modifier un champ le verrouille. Déverrouiller permet au conseiller de le recalculer au prochain choix.</p><div id="g-locks">'+Object.entries(noms).map(([k,t])=>'<label class="check"><input type="checkbox" data-lock="'+k+'">'+t+'</label>').join('')+'</div>'+btn('g-libre','Tout remettre en automatique')+'</details>';
  $('usages').onclick=e=>{
    const b=e.target.closest('[data-cible]');if(!b)return;
    cible=+b.dataset.cible;
    ambitions.querySelector('[data-ambition=long]').setAttribute('aria-pressed',String(cible===paliers.at(-1)));intentions();enAttente=true;estimer();
  };
  $('ressources-guide').addEventListener('input',e=>{
    if(e.target!==f.cout_h)enAttente=true;
    estimer();
  });
  $('g-figures').onclick=e=>{
    if(e.target.id==='voir-livre'){
      $('aide-modele').open=true;$('redaction').open=true;
      $('livre-position').focus({preventScroll:true});
      $('trajet-token').scrollIntoView({block:'start'});
      return;
    }
    const action=e.target.closest('[data-essai]');
    if(!action)return;
    const k=action.dataset.essai;
    if($(k).disabled||action.getAttribute("aria-pressed")==="true")return;
    avant=dernier;
    $(k).value=action.dataset.val;
    $(k).dispatchEvent(new Event('input',{bubbles:true}));
    $('g-figures').querySelector('[data-essai="'+k+'"][aria-pressed=true]')?.focus({preventScroll:true});
  };
  let etageVu=0, param='experts',ancienneCible=cible;
  const ambitions=$('ambitions');
  function intentions(){
    const actifs=[...ambitions.querySelectorAll('[aria-pressed=true]')].map(b=>b.dataset.ambition);
    const taille=actifs.includes('taille'),vite=actifs.includes('vitesse');
    $('priorite').value=taille===vite?1:taille?2:0;
    $('arbitrage').textContent=(taille&&vite?'On cherchera un compromis. Compare la taille totale et le débit mesuré avant de choisir.':taille?'On cherchera à remplir la mémoire disponible avec une marge de sécurité.':vite?'Le test matériel départagera les variantes au débit mesuré.':'Combine ces souhaits ou conserve le compromis proposé.')+(actifs.includes('long')?' Le million est une cible progressive à valider sur des textes de plus en plus longs.':'');
  }
  intentions();
  ambitions.onclick=e=>{
    const b=e.target.closest('button');if(!b)return;
    const oui=b.getAttribute('aria-pressed')!=='true';
    b.setAttribute('aria-pressed',oui);
    if(b.dataset.ambition==='long'){
      if(oui){ancienneCible=cible;cible=paliers.at(-1);}else cible=ancienneCible;
    }
    intentions();enAttente=true;estimer();
  };
  $('priorite').onchange=()=>{
    for(const b of ambitions.children)if(b.dataset.ambition!=='long')b.setAttribute('aria-pressed',String(+must(b)===+$('priorite').value));
    function must(b){return b.dataset.ambition==='taille'?2:0;}
    intentions();
  };
  function plier(titre,champs){
    const labels=champs.map(k=>f[k].closest('label'));
    const d=document.createElement('details');d.className='pli';
    d.innerHTML='<summary>'+titre+'</summary><div class="fields"></div>';
    labels[0].parentElement.after(d);d.lastChild.append(...labels);
  }

  plier('Régler les lots, la vitesse d’apprentissage et les validations',['batch','lr','report','refresh']);
  f.lr.closest('details').append($('lr-auto').closest('.checks'));
  const hf=f.hf_config.closest('.fields'),detailsHF=document.createElement('details');
  detailsHF.className='pli';detailsHF.innerHTML='<summary>Partition, limite et lecture en continu</summary>';
  hf.before(detailsHF);detailsHF.append(hf);
  const explications={
    layers:'Davantage de couches permettent plus de transformations successives. Commence par réduire leur nombre si chaque pas est trop lent.',
    width:'Une largeur doublée peut quadrupler le poids des experts. Réduis-la si les poids occupent déjà la mémoire disponible.',
    etages:'Chaque étage apprend à prédire la suite. Trop d’étages pour peu de couches laissent peu de transformations entre deux prédictions.',
    experts:'À nombre d’experts actifs constant, ajouter des experts répartit les exemples entre davantage de poids. Réduis leur nombre si les données sont rares.',
    top_k:'Augmente cette valeur pour combiner davantage de spécialistes à chaque token. Diminue-la pour réduire le travail par token.',
    contexte:'Choisis une longueur comparable à tes exemples. Doubler la longueur peut quadrupler le travail de l’attention complète.',
    vocab:'Plus de morceaux de mots connus peuvent raccourcir les textes encodés. Un vocabulaire réduit allège la table de prédiction.'
  };
  $('ouvrir-profils').onclick=()=>{
    if($('profil-etages').value==='uniforme'){
      $('profil-etages').value='personnalise';
      $('profil-etages').dispatchEvent(new Event('change'));
    }

    $('editeur-etages').scrollIntoView({block:'center'});
  };
  function comparerExperts(c,p){
    const cible=$('comparateur-experts'),perso=!!c.couches_etages;
    const champ=k=>perso?$('editeur-etages').children[etageVu]?.querySelector('[data-profil="'+k+'"]'):k==='experts_etages'?f.experts:$('largeurs_experts');
    const e=p.experts,d=c.width;
    if(!e){htmlSiChange(cible,'<p>Étage dense. Ajoute des experts pour comparer leurs dimensions.</p>');return;}
    const branche=(nb,h)=>{
      const taille=(2*d+1)*h+d;
      const total=nb*(taille+d+1),actifs=Math.min(nb,p.top_k)*taille+nb*(d+1);
      return {nb,h,total,actifs};
    };
    const actuel=branche(e,p.h);
    const variantes=[Math.floor(e/2),e,2*e].filter(nb=>nb>=Math.min(e,p.top_k)&&nb<=128).map(nb=>branche(nb,Math.round((actuel.total/nb-2*d-1)/(2*d+1)))).filter(v=>v.h>=1&&v.h<=65536);
    const max=Math.max(...variantes.map(v=>v.actifs));
    const ferme=champ('experts_etages')?.disabled||c.reprise_pages;
    htmlSiChange(cible,'<h4>'+(perso?'Étage '+etageVu:'Tous les étages')+' · Top-K '+p.top_k+'</h4><p>Un spécialiste transforme '+n(d)+' valeurs en '+n(p.h)+', puis revient à '+n(d)+'. Il contient '+n(p.wExpert)+' paramètres.'+(p.partage?' Le partagé en ajoute '+n(p.partage)+' à chaque passage.':'')+'</p>'+
      '<p class="hint">Par couche, spécialistes et routeur seuls. La barre représente les poids actifs par token. Clique pour appliquer une variante.</p>'+
      variantes.map(v=>'<button type="button" class="variante-expert" data-nb="'+v.nb+'" data-h="'+v.h+'" aria-pressed="'+(v.nb===e)+'" '+(ferme?'disabled':'')+'><b>'+n(v.nb)+' × '+n(v.h)+'</b><span>'+n(v.total)+' au total · '+n(v.actifs)+' actifs</span><i style="width:'+100*v.actifs/max+'%"></i></button>').join(''));
    cible.onclick=ev=>{
      const b=ev.target.closest('[data-nb]');if(!b||b.disabled||+b.dataset.nb===e)return;
      avant=dernier;
      champ('experts_etages').value=b.dataset.nb;
      champ('largeurs_experts').value=b.dataset.h;
      verrous.add('experts');
      champ('largeurs_experts').dispatchEvent(new Event('input',{bubbles:true}));
    };
  }
  // Les commandes du livre sont locales à la démonstration.
  let exemple=0;
  const curseur=$('livre-position'), projection=$('livre-long');
  for(const el of [curseur,projection])el.addEventListener('input',e=>{
    e.stopPropagation();
    schema(config());
  });
  for(const bouton of document.querySelectorAll('[data-redaction]'))bouton.onclick=()=>{
    $('aide-modele').open=true;$('redaction').open=true;
    $('redaction').querySelector('summary').focus({preventScroll:true});
    $('trajet-token').scrollIntoView({block:'start'});
  };
  $('autre-route').onclick=()=>{exemple++;schema(config());};

  function redaction(c,p,k){
    const a=c.attention_config, i=etageVu, t=Math.max(1,c.tranche||1);
    const page=Math.max(1,a.page||256),fen=valeur(a.fenetres,i),dist=valeur(a.distantes,i);
    const total=Math.max(1,projection.checked?Math.max(1048576,c.contexte):c.contexte);
    const pos=Math.max(1,Math.round(total*curseur.value/1000));
    const local=fen?Math.min(fen,pos):pos;
    // Au début de chaque page, seules les pages entièrement sorties sont archivées.
    const archives=fen?Math.max(0,Math.floor((pos-1)/page)-Math.ceil(fen/page)):0;
    const prises=Math.min(archives,dist),ancien=prises*page;
    const h=tetes(c.width),kv=a.kv_heads||h, facteur=a.facteur||1;
    const pagine=c.stockage==='ram'||c.stockage==='disque';
    const selection=new Set(Array.from({length:k},(_,j)=>(Math.floor(exemple/2)+(exemple%2?j:Math.floor(j*p.experts/k)))%p.experts));
    const groupes=new Set([...selection].map(j=>Math.floor(j/t)));
    $('livre-lot').textContent='Un lot réunit '+n(c.batch)+' textes de '+n(c.contexte)+' tokens maximum, soit jusqu’à '+n(c.batch*c.contexte)+' positions. Un texte court laisse une partie de cette capacité inutilisée.'+(pagine?' Un paquet fait passer '+n(Math.min(c.refresh,c.pas))+' lots au maximum par le même étage avant de passer au suivant.':'');
    $('autre-route').hidden=!k||k===p.experts;
    $('livre-lecture').textContent='E'+i+' · token '+n(pos)+' sur '+n(total)+(projection.checked?' · projection':' · contexte configuré');
    const bande=(v,classe)=>'<span class="'+classe+'" style="width:'+100*v/pos+'%"></span>';
    const carte=Array.from({length:Math.min(prises,64)},(_,j)=>{
      const index=Math.floor((j+.5)*archives/Math.min(prises,64));
      return '<i style="left:'+100*index*page/pos+'%;width:'+100*page/pos+'%"></i>';
    }).join('');
    const bureaux=Array.from({length:p.experts},(_,j)=>'<i class="'+(selection.has(j)?'choisi':'')+(pagine&&j%t===0?' debut':'')+'" title="Expert '+(j+1)+(pagine?' · tranche '+(1+Math.floor(j/t)):'')+'"></i>').join('');
    htmlSiChange($('livre-equipe'),'<h4>La rédaction · E'+i+'</h4>'+
      (k?'<p>Pour un token, le chef de rubrique choisit <b>'+k+' spécialistes sur '+p.experts+'</b> dans une couche. Dans cet étage, le texte passe par '+p.couches+' couches, soit '+n(k*p.couches)+' consultations par token.'+(c.partage?' Un généraliste de largeur '+n(p.q)+' intervient aussi à chaque couche.':'')+'</p>'+
      '<div class="redac-equipe" aria-hidden="true">'+bureaux+'</div>'+
      (pagine?'<p>Chaque trait sépare les tranches. Les spécialistes en vert occupent ici <b>'+groupes.size+' tranches sur '+Math.ceil(p.experts/t)+'</b>. Le bureau GPU déplie jusqu’à '+t+' spécialistes à la fois. Plusieurs tokens partagent un passage. Le lot entier peut solliciter davantage de tranches.</p>'+
      '<p class="hint">'+(c.stockage==='ram'?'Les dossiers INT4 restent en RAM entre les paquets.':'Le disque conserve les dossiers INT4 entre les paquets.')+' '+(c.cache_mio?'Le placard GPU de '+n(c.cache_mio)+' Mio garde des tranches compressées pour éviter des transferts.':'Sans cache, les tranches sont relues à chaque passage.')+(c.anticiper?' La prochaine livraison est préparée pendant le calcul.':' Le préchargement est coupé.')+'</p>':'<p>En mode standard les spécialistes ne sont pas découpés en tranches INT4.</p>'):'<p>Équipe dense · tous les tokens passent par le même réseau.</p>'));
    htmlSiChange($('livre-carte'),'<div class="redac-bande" aria-hidden="true">'+bande(pos-local,'passe')+bande(local,'recent')+carte+'</div>'+
      '<div class="redac-legende"><b>'+n(local)+' récents</b><b>'+n(ancien)+' rappelés</b><span>'+n(pos-local-ancien)+' hors lecture</span></div>'+
      '<p>'+(fen?'Le pupitre montre les '+n(fen)+' derniers tokens au maximum. ':'Fenêtre à zéro, tout le texte déjà lu tient sur le pupitre. ')+
      (local===pos?'Tout est visible ici. Inutile de chercher dans les archives.':!dist?'Cet étage ne rappelle aucune page ancienne.':!archives?'Aucune page entière n’est encore archivée au début de la page courante.':'Le documentaliste choisit '+n(prises)+' page(s) de '+n(page)+' tokens parmi '+n(archives)+' grâce à leurs résumés. La première requête de la page courante guide ce choix. Un indice peut lui échapper.')+'</p>'+
      '<p class="hint">Vert · texte récent. Violet · exemple de rappel, jusqu’à '+n(dist)+' pages. Gris · hors lecture directe. Les marques fines sont agrandies et limitées à 64. Les compteurs donnent les volumes exacts de cet exemple.</p>'+
      '<p>'+h+' lecteurs partagent '+kv+' jeux de fiches KV. La clé sert à retrouver une fiche, la valeur fournit son contenu. En génération, les anciennes pages sont '+(a.bits?'compressées en INT'+a.bits:'en précision native')+(a.cpu?' en RAM':' sur le périphérique de calcul')+'. Ces réglages de stockage ne compressent pas les activations d’entraînement.</p>'+
      '<p>La règle graduée RoPE situe les mots. À E'+i+', base '+n(valeur(a.bases,i)||10000)+', la position '+n(pos-1)+' devient '+n((pos-1)/facteur)+' après division par '+n(facteur)+'. Resserrer les graduations ne garantit pas le rappel.</p>');

  }
  function schema(c){
    const a=parametresTexte(c),ps=a.profils;
    if(!ps.length)return;
    etageVu=Math.min(etageVu,ps.length-1);
    const essais=$('essai-experts').children;
    essais[0].disabled=f.experts.disabled||c.experts<=c.top_k;
    essais[1].disabled=f.experts.disabled||c.experts>=+f.experts.max||c.experts+1<c.top_k;
    const p=ps[etageVu],k=Math.min(p.top_k,p.experts);
    htmlSiChange($('trajet-token'),ps.map((v,i)=>'<button type="button" aria-pressed="'+(etageVu===i)+'" data-etage="'+i+'"><b>E'+i+'</b><small>'+v.couches+' couche'+(v.couches===1?'':'s')+'</small><small>'+n(v.poids/1e6)+' M</small></button>').join(''));
    comparerExperts(c,p);
    redaction(c,p,k);
    htmlSiChange($('lecture-token'),'<strong>Étage '+etageVu+' · '+n(p.actifs/1e6)+' M de paramètres actifs par token</strong>'+(p.experts?'<p>Sur chaque couche, le routeur choisit '+k+' experts sur '+p.experts+(c.partage?'. Un expert partagé traite aussi tous les tokens.':'.')+' Avec un routage équilibré, chaque spécialiste reçoit environ '+n(100*k/p.experts)+' % des tokens.</p>':'<p>Chaque token traverse le même bloc dense.</p>')+'<p class="hint">'+(etageVu+1<ps.length?'Cet étage prédit la suite et transmet sa représentation à E'+(etageVu+1)+'.':'Dernier étage du modèle.')+' Les tailles par étage excluent la table commune de vocabulaire.</p>');
    const reco=propositions.find(r=>r.conseille);
    const v=reco?.p[param];
    const raison=['limiter le calcul par token et favoriser le débit','équilibrer le nombre de poids et le travail par token','augmenter le nombre de poids dans la mémoire disponible'][+$('priorite').value];
    htmlSiChange($('aide-dim'),'<b>'+champs[param][0]+' · '+n(c[param])+'</b><p>'+champs[param][5]+'</p><p>'+explications[param]+'</p><p>'+(verrous.has(param)?'Ton choix est verrouillé pour les prochaines propositions.':v!=null?'Repère pour ta priorité · '+n(v)+' pour '+raison+'. Cette valeur dépend des autres dimensions proposées.':'La configuration actuelle détermine cette valeur.')+'</p>');
  }
  $('essai-experts').onclick=e=>{
    const variation=e.target.dataset.variation;
    if(variation==null)return;
    if(+variation===0){

      $('dimensions').scrollIntoView({block:'center'});
      $('dimensions').querySelector('input:not(:disabled)')?.focus({preventScroll:true});
      return;
    }
    avant=dernier;
    f.experts.value=+f.experts.value+Number(variation);
    f.experts.dispatchEvent(new Event('input',{bubbles:true}));
  };
  $('trajet-token').onclick=e=>{
    const b=e.target.closest('button');if(!b)return;
    etageVu=+b.dataset.etage;schema(config());$('trajet-token').children[etageVu].focus({preventScroll:true});
  };
  for(const type of ['focusin','input'])$('architecture').addEventListener(type,e=>{
    if(Object.hasOwn(explications,e.target.name)){param=e.target.name;schema(config());}
  });
  $('g-locks').onchange=e=>{const k=e.target.dataset.lock;if(e.target.checked)verrous.add(k);else verrous.delete(k);estimer();};
  $('g-libre').onclick=()=>{verrous.clear();estimer();};
  form.addEventListener('input',e=>{
    const el=e.target,k=el.closest('#pilotage')?'kernels':el.dataset.profil||el.name||el.id;
    if(!Object.hasOwn(noms,k))return;
    if(el.closest('#g-locks'))return;
    if(dernier&&(!avant||choix))avant=dernier;
    verrous.add(k);choix='';enAttente=true;
  },true);
  form.addEventListener('change',e=>{
    if([f.base,f.mode].includes(e.target)){avant=null;choix='';enAttente=false;}
  });
  function trajet(c,b){
    const depart=c.mode==='nouveau'?0:b?.config.contexte||0;
    const prochain=depart?Math.min(cible,paliers.find(v=>v>depart)||depart):Math.min(2048,cible);
    return {depart,prochain:Math.max(depart,prochain)};
  }
  const seuilModele=()=>Number($('minimum-guide').value)*1e9;
  const tailleLisible=x=>x>=1e9?n(x/1e9)+' Md':n(x/1e6)+' M';
  function proposer(c,b,i){
    const grandeBase=c.mode==='nouveau'&&seuilModele()>0;
    const neuf=c.mode==='nouveau',cuda=c.device!=='cpu';
    const {depart,prochain}=trajet(c,b);
    const mem=(cuda?gpu(c)?.libre:telemetrie?.ressources?.ram?.libre)??4*2**30;
    const p={...c,attention_config:{...c.attention_config}};
    const grand=cible>=8192;
    const modifier=(k,v)=>{if(!verrous.has(k))p[k]=v;};
    const reglerA=(k,v)=>{if(!verrous.has(k))p.attention_config[k]=v;};
    const precision=+$('g-reglage-1').value,couverture=+$('g-reglage-0').value;
    if(neuf){
      modifier('etages',Math.min(c.layers,4));
      modifier('layers',Math.max(p.etages,[4,8,12][i]));
      modifier('experts',[2,4,8][i]);
      modifier('top_k',Math.min(p.experts||1,i===0?1:2));
      if(!verrous.has('width'))p.width=(cuda?[192,320,512]:[64,128,192])[i];
      if(c.mode==='nouveau'&&!verrous.has('moteur'))p.moteur=cuda?(grandeBase?'hybride4':['adamw','hybride8','hybride4'][i]):'adamw';
      if(!verrous.has('moteur'))p.adam8bit=false;
      p.liberer=true;
      modifier('checkpointing',grandeBase||i===2);
    }
    modifier('contexte',prochain);
    modifier('batch',Math.max(1,Math.floor((cuda?[2048,1024,512]:[512,512,512])[i]/p.contexte)));
    if(neuf&&cuda&&!verrous.has('kernels'))p.kernels={mode:i===0?'optimise':'adaptatif',operations:casesKernels.map(e=>e.dataset.kernel),ordonnanceur:true};
    if(neuf&&cuda&&!verrous.has('kernels'))p.attention_config.groupe=true;
    if(grand||p.contexte>2048){
      if(neuf){
        const h=tetes(p.width),limite=[1,Math.ceil(h/2),h][precision];
        const kv=Array.from({length:limite},(_,j)=>j+1).filter(j=>h%j===0).at(-1);
        reglerA('kv_heads',kv===h?0:kv);
      }
      const fen=Array.from({length:p.etages},(_,j)=>Math.min(32768,[512,1024,2048][couverture]*2**j));
      reglerA('fenetres',fen);
      reglerA('distantes',fen.map((_,j)=>j>=Math.floor(p.etages/2)?[1,4,8][couverture]:0));
      reglerA('page',[128,256,512][couverture]);
      reglerA('bits',[4,8,0][precision]);
    }else if(neuf){
      for(const k of ['fenetres','distantes','page','bits','kv_heads'])if(!verrous.has(k))delete p.attention_config[k];
    }
    if(depart&&p.contexte>depart)reglerA('facteur',(b.config.attention_config?.facteur||1)*p.contexte/depart);
    if(!verrous.has('lr')&&neuf){
      p.lr_auto=p.moteur==='adamw';
      if(!p.lr_auto)p.lr=0.00006;
    }
    const calcul=()=>{
      const a=parametresTexte(p);
      const m=memoireEntrainement(p,a.profils,a.total,0);
      return {p,total:a.total,actifs:a.actifs,vram:m.vram,ram:m.relaisRam};
    };
    let r=calcul();
    while(r.vram>mem*.75&&p.batch>1&&!verrous.has('batch')){p.batch=Math.ceil(p.batch/2);r=calcul();}
    while(neuf&&!verrous.has('width')&&p.width>64&&r.vram>mem*.75){
      p.width=Math.max(64,p.width-64);
      if(!verrous.has('kv_heads')&&tetes(p.width)%(p.attention_config.kv_heads||1))p.attention_config.kv_heads=1;
      r=calcul();
    }
    if(grandeBase&&(cuda?gpu(c)?.libre:telemetrie?.ressources?.ram?.libre)){
      // Chercher la largeur admissible pour plusieurs profondeurs et nombres d’experts.
      const liste=(k,choix)=>verrous.has(k)?[p[k]]:choix;
      const origine={...p,attention_config:{...p.attention_config}};
      let meilleur=null;
      for(const layers of liste('layers',[8,12,16,20,24,28,32])){
        if(layers<p.etages)continue;
        for(const experts of liste('experts',[4,8,12,16,24,32,48,64,96,128])){
          if(experts&&experts<p.top_k)continue;
          Object.assign(p,{layers,experts});
          for(const width of liste('width',[256,320,384,448,512,576,640,704,768,832,896,960,1024,1152,1280,1536,1792,2048,2560,3072,3584,4096])){
            p.width=width;
            const h=tetes(width);
            if(grand||p.contexte>2048){
              const limite=[1,Math.ceil(h/2),h][precision];
              const kv=Array.from({length:limite},(_,j)=>j+1).filter(j=>h%j===0).at(-1);
              reglerA('kv_heads',kv===h?0:kv);
            }
            if(h%(p.attention_config.kv_heads||1))continue;
            const t=calcul();
            if(t.vram>mem*.80)break;
            if(t.ram>(telemetrie?.ressources?.ram?.libre??Infinity)*.8)continue;
            if(t.total<seuilModele())continue;
            // Le coût actif est un indicateur de calcul, pas une mesure de débit.
            const score=i===0?-t.actifs:i===1?t.total/(1+t.actifs/seuilModele()+p.experts/64):t.total;
            if(!meilleur||score>meilleur.score)meilleur={score,p:{...p,attention_config:{...p.attention_config}}};
          }
        }
      }
      Object.assign(p,meilleur?.p||origine);r=calcul();
      r.recherche=!!meilleur;
    }
    const invalide=p.attention_config.distantes?.some((q,k)=>q>0&&!valeur(p.attention_config.fenetres,k));
    const erreur=invalide||p.layers<p.etages||p.experts&&p.top_k>p.experts||tetes(p.width)%(p.attention_config.kv_heads||1);
    r.raison=erreur?'Verrous incompatibles':r.vram>mem*.85?'Mémoire trop juste':r.ram>(telemetrie?.ressources?.ram?.libre??Infinity)*.8?'RAM trop juste':'';
    r.id=signature(p);return r;
  }
  function compatible(c){
    return c.mode==='nouveau'&&!c.vision&&!c.workers.trim()&&!c.offload&&c.etage_actif===-1&&!c.compile&&$('profil-etages').value==='uniforme';
  }
  function appliquer(r){
    const c=config(),p=r.p;
    avant=dernier;
    if(c.stockage!=='standard'){
      regler(Object.fromEntries(['width','layers','etages','experts','top_k','batch'].map(k=>[k,p[k]])));
      enAttente=false;estimer();return;
    }
    const values={};
    for(const k of ['width','layers','etages','experts','top_k','batch','moteur','lr_auto','lr','checkpointing','liberer','adam8bit','contexte'])values[k]=p[k];
    if(c.mode!=='nouveau'){
      const b=catalog.find(m=>m.id===c.base);
      values.extension=p.contexte>b.config.contexte;
      for(const k of ['width','layers','etages','experts','top_k'])delete values[k];
    }
    reglerAttention(p.attention_config);reglerKernels(p.kernels);
    regler(values);choix=signature(config());enAttente=false;
    const m=mesures.get(r.id);
    const pas=pasPourDuree(p,m?.debit);
    if(pas!=null)f.pas.value=pas;
    estimer();
  }
  function capacitePaginee(c){
    propositions=[];
    const espace=espacesPages[c.volume_pages];
    const libre=c.volume_pages==='studio'?telemetrie?.ressources?.disque?.libre:espace?.libre;
    const ram=telemetrie?.ressources?.ram?.libre,vram=gpu(c)?.libre;
    if(c.reprise_pages)return '<p>La reprise vérifie les dimensions et le corpus avant de modifier les poids.</p>';
    if(!compatible(c)||!ram||!libre||!vram)return '<p>La recherche de capacité nécessite un GPU détecté, un volume accessible et un modèle texte uniforme local. Pour un profil personnalisé, consulte directement les jauges.</p>';
    const choix=(k,options)=>verrous.has(k)?[c[k]]:options;
    const p={...c};
    if(!verrous.has('batch'))p.batch=1;
    if(!verrous.has('top_k'))p.top_k=2;
    let maxi=0,candidat=null;
    for(const etages of choix('etages',[4,8,12,16,24,32])){
      for(const layers of choix('layers',[etages,2*etages,3*etages,4*etages])){
        if(layers<etages||layers>128)continue;
        for(const experts of choix('experts',[16,32,64,96,128])){
          if(experts<p.top_k)continue;
          for(const width of choix('width',[384,512,640,768,896,1024,1152,1280,1408,1536,1792,2048,2304,2560,3072,3584,4096])){
            if(tetes(width)%(p.attention_config.kv_heads||1))continue;
            Object.assign(p,{width,experts,layers,etages});
            const m=memoirePages(p,profilsEtages(p));
            const disque=2*(m.poidsCheckpoint+m.optimiseurCheckpoint);
            if(disque>libre*.9||m.residentCpu+m.relaisRam>ram*.8||m.vram>vram*.8)break;
            const score=2*width*(p.largeurs_experts?.[0]||3*width)*layers*experts;
            if(score>maxi){maxi=score;candidat={p:{...p},vram:m.vram,disque};}
          }
        }
      }
    }
    if(!candidat)return '<p>Les marges sont insuffisantes. Réduis le contexte ou la tranche, ou libère les valeurs verrouillées.</p>';
    const a=parametresTexte(candidat.p);
    if(a.total<seuilModele())return '<p>La plus grande configuration paginée trouvée atteint '+tailleLisible(a.total)+' paramètres, sous le seuil de '+tailleLisible(seuilModele())+'. Vérifie les verrous, le contexte et les volumes disponibles.</p>';
    propositions=[candidat];
    const q=candidat.p;
    return '<div class="guide"><b>Limite simulée · '+n(a.total/1e9)+' Md de paramètres</b><p>'+q.layers+' couches · '+q.etages+' étages · largeur '+q.width+' · '+q.experts+' experts · '+q.top_k+' actifs · lot '+q.batch+' · '+gio(candidat.disque)+' sur disque</p><p>Cette recherche maximise les poids des experts parmi les formes explorées avec ton contexte. Elle réserve 20 % de RAM et de VRAM et 10 % du disque. Le débit et la qualité restent à vérifier.</p><button type="button" data-adopter="0">Essayer ces dimensions</button></div>';
  }
  function variantes(c,b,neuf,pref){
    const vus=new Set();
    const propositions=(neuf?[0,1,2]:[pref]).map(i=>({...proposer(c,b,i),profil:i})).filter(r=>{
      if(!neuf||!seuilModele())return true;
      if(!r.recherche||r.raison||r.total<seuilModele())return false;
      const p=r.p,cle=[p.layers,p.width,p.experts,p.top_k,p.etages].join('/');
      if(vus.has(cle))return false;
      vus.add(cle);return true;
    });
    const prioritaire=propositions.find(r=>r.profil===pref)||(pref===0?propositions[0]:propositions.at(-1));
    if(!prioritaire)return {propositions,recommande:null};
    const valid=propositions.filter(r=>!r.raison&&mesures.get(r.id)?.debit);
    const recommande=pref===0&&valid.length?valid.sort((a,b)=>mesures.get(b.id).debit-mesures.get(a.id).debit)[0]:
      prioritaire.raison?propositions.filter(r=>!r.raison).at(-1):prioritaire;
    for(const r of propositions)r.conseille=r===recommande;
    return {propositions,recommande};
  }
  function pasPourDuree(p,debit){
    const minutes=+$('minutes-guide').value;
    if(!(minutes>0&&debit>0&&p.batch*p.contexte>0))return null;
    return Math.min(+f.pas.max,Math.max(1,Math.floor(debit*60*minutes/(p.batch*p.contexte))));
  }
  function expliquerPriorite(c,b,infos,pref){
    const pagine=c.stockage!=='standard',neuf=compatible(c);
    const extension=b&&['resume','finetune'].includes(c.mode)&&!c.vision&&!c.workers.trim()&&!c.cycle_etages&&c.cycle_sft_passages==null&&c.etage_actif===-1&&cible>b.config.contexte;
    const minutes=+$('minutes-guide').value;
    let texte,tempsVise='Tes '+n(c.pas)+' pas restent inchangés.';
    if(pagine){
      texte='<b>En INT4 paginé, la priorité ne change rien.</b><p>Le conseiller cherche la plus grande capacité compatible parmi les dimensions explorées pour un nouveau modèle uniforme. Avec des étages personnalisés ou une reprise, tes dimensions restent les tiennes.</p>';
      if(minutes>0)tempsVise+=' Pour lire les '+n(infos.tokens)+' tokens prévus en '+n(minutes)+' min, il faudrait tenir environ '+n(infos.tokens/(60*minutes))+' tokens/s.';
    }else if(!neuf&&!extension){
      texte='<b>Ces préférences ne modifient pas ce modèle.</b><p>Le comparatif concerne les nouveaux modèles texte uniformes locaux et certaines extensions du contexte. Tes réglages actuels sont conservés.</p>';
    }else{
      const {recommande:r,propositions:liste}=variantes(c,b,neuf,pref);
      const raisons=['La priorité débit vise moins de paramètres actifs par token. Un modèle peut contenir beaucoup de spécialistes et en consulter très peu. Seule une mesure confirme la vitesse.',
        'Équilibre favorise la capacité tout en limitant le calcul par token et la multiplication des experts.',
        'Pour explorer la taille maximale, le conseiller cherche à loger davantage de poids. À durée égale, un gros modèle peut lire trop peu de texte pour tirer parti de cette capacité.'];
      texte='<b>'+(neuf?raisons[pref]:'Extension du contexte · les poids et les dimensions sont conservés. La priorité peut modifier le nombre de séquences par lot.')+'</b>';
      if(r){
        const p=r.p,debit=mesures.get(r.id)?.debit,pas=pasPourDuree(p,debit);
        const nom=neuf?titres[r.profil]:'Prochain palier';
        texte+='<p>Proposition conseillée · <strong>'+nom+'</strong> · '+p.layers+' couches · largeur '+n(p.width)+' · lot de '+n(p.batch)+' · contexte '+n(p.contexte)+'.</p>'+
          '<div class="g-impact-chiffres"><span>Capacité<b>'+tailleLisible(r.total)+' de poids</b></span><span>Travail par token<b>'+n(r.actifs/1e6)+' M actifs</b></span><span>'+(c.device==='cpu'?'Mémoire':'VRAM')+' estimée<b>'+gio(r.vram)+'</b></span></div>'+
          '<p class="hint">'+(neuf&&pref===0?(debit?'Le profil mesuré le plus rapide parmi les candidats valides est privilégié. ':'Vitesse à confirmer sur ta machine. '):'')+'Les verrous et la mémoire peuvent limiter le choix. Pour changer le modèle, clique sur « Appliquer » dans Modèle.</p>';
        if(pas!=null)tempsVise='Pour '+n(minutes)+' min, appliquer cette proposition règle le budget à '+n(pas)+' pas au lieu de '+n(c.pas)+' selon le débit mesuré, hors validations et sauvegardes.';
        else if(neuf)tempsVise+=minutes>0?' Pour convertir '+n(minutes)+' min en pas, utilise « Tester sur ma machine » dans Modèle, puis applique la proposition mesurée.':'Après une mesure, tu peux indiquer une durée pour calculer les pas à appliquer.';
      }else texte+='<p>Aucune variante compatible avec ce seuil de '+tailleLisible(seuilModele())+'. Dans Modèle, vérifie les verrous ou choisis les experts INT4 en RAM.</p>';
    }
    htmlSiChange($('impact-priorite'),texte);
    texteSiChange($('impact-minutes'),tempsVise);
  }
  function comparer(c,b){
    $('taille-guide').hidden=!compatible(c)||!!c.reprise_pages;
    if(c.stockage!=='standard')return capacitePaginee(c);
    const neuf=compatible(c),extension=b&&['resume','finetune'].includes(c.mode)&&!c.vision&&!c.workers.trim()&&!c.cycle_etages&&c.cycle_sft_passages==null&&c.etage_actif===-1;
    const pref=+$('priorite').value;
    if(!neuf&&!extension){
      propositions=[];
      return '<div class="guide"><b>Configuration personnalisée</b><p>Le conseiller compare les nouveaux modèles texte uniformes sur une machine. Ta configuration est conservée. Déplie les réglages des étages, des machines ou de la vision pour les modifier.</p></div>';
    }
    if(extension&&cible<=b.config.contexte){
      propositions=[];return '<div class="guide"><b>Poids conservés · '+n(b.config.contexte)+' tokens</b><p>La base couvre déjà la cible demandée. Ses têtes KV sont fixées par les poids. Pour augmenter le contexte, choisis une cible plus élevée dans le comparateur du modèle.</p></div>';
    }
    const comparaison=variantes(c,b,neuf,pref);
    propositions=comparaison.propositions;
    const recommande=comparaison.recommande;
    if(!propositions.length)return '<h3>Aucune proposition à partir de '+tailleLisible(seuilModele())+'</h3><p>Le simulateur n’a trouvé aucune variante compatible avec la mémoire détectée et tes verrous. Essaie les experts INT4 en RAM dans « Où garder les poids du modèle ? », réduis le contexte ou libère des valeurs verrouillées.</p>';
    const contenu=propositions.map((r,i)=>{
      const p=r.p,m=mesures.get(r.id),retenu=choix===r.id&&choix===signature(c);
      const duree=m?.debit?p.pas*p.batch*p.contexte/m.debit:0;
      const pas=pasPourDuree(p,m?.debit);
      const volume=(pas??p.pas)*p.contexte*p.batch;
      const ratio=volume/r.total;
      const exposition=neuf?'<p>'+n(volume)+' tokens maximum<br>'+(ratio<.01?'moins de 0,01':n(ratio))+' token(s) par paramètre</p>':'';
      return '<article class="g-proposition '+(r===recommande?'g-reco':'')+'"><small>'+(retenu?'Appliquée ✓':r===recommande?'Conseillée':'Variante')+'</small><h4>'+(neuf?titres[r.profil]:'Prochain palier')+'</h4><strong>'+(r.total>=1e9?n(r.total/1e9)+' Md':n(r.total/1e6)+' M')+'</strong><small>'+n(r.actifs/1e6)+' M actifs par token</small><p>'+p.layers+' couches · largeur '+p.width+'<br>'+p.experts+' experts · '+p.top_k+' choisis<br>'+n(p.contexte)+' tokens · batch '+p.batch+'</p><p>'+gio(r.vram)+' estimés<br>'+(m?.debit?n(m.debit)+' tok/s mesurés<br>'+temps(duree)+' pour '+n(p.pas)+' pas'+(m.pic?'<br>Pic mesuré '+gio(m.pic):'')+(m.appels?'<br>Kernels exécutés · '+esc(Object.entries(m.appels).map(([k,v])=>k+' × '+n(v)).join(', ')||'aucun'):''):'Débit non mesuré')+'</p>'+
        exposition+(pas?'<p>'+n(pas)+' pas proposés pour ton budget</p>':'')+'<small>'+esc(r.raison||m?.erreur||'')+'</small><button type="button" class="'+(r===recommande?'primary':'subtle')+'" data-adopter="'+i+'" '+(r.raison||enCours?'disabled':'')+'>'+(retenu?'Réappliquer':'Appliquer')+'</button></article>';
    }).join('');
    const titre=seuilModele()?'Modèles à partir de '+tailleLisible(seuilModele()):'Expérimentation · validation du processus';
    const explication=seuilModele()?'Rapide réduit les poids actifs par token. Équilibrée limite aussi le nombre de spécialistes. Capacité locale maximise les poids parmi les variantes explorées. Le simulateur réserve 20 % de mémoire. Le volume suppose des lots pleins. Un faible ratio indique peu de texte par rapport à la taille totale, sans prédire la qualité du MoE.':'Ces profils servent à vérifier les données et le déroulement du run à faible coût.';
    return '<h3>'+(neuf?titre:'Étendre la base')+'</h3><div class="g-variantes">'+contenu+'</div><p class="hint">'+(neuf?explication:'L’interpolation est calculée depuis le dernier checkpoint. Contrôle le rappel avant de poursuivre.')+'</p>'+
      (neuf?'<div class="actions"><button type="button" id="g-tester" '+(enCours?'disabled':'')+'>Tester sur ma machine</button></div><p class="hint">Deux pas de chauffe puis trois pas sur des tokens synthétiques, sans sauvegarde. Les durées supposent des lots pleins et excluent validations et sauvegardes. Avec un budget en minutes, Appliquer ajuste aussi les pas après mesure.</p>':'');
  }
  $('conseiller').onclick=async e=>{
    const i=e.target.dataset.adopter;
    if(i!=null){appliquer(propositions[+i]);return;}
    if(e.target.id!=='g-tester'||enCours)return;
    const liste=propositions.slice();memoireSonde=telemetrie?.ressources;enCours=true;estimer();
    try{
      for(const [j,r] of liste.entries()){
        if(r.raison)continue;
        $('g-sonde').textContent='Test '+(j+1)+' / '+liste.length+' · '+titres[r.profil]+'…';
        try{mesures.set(r.id,await api('guide/sonde',r.p));}
        catch(err){mesures.set(r.id,{erreur:err.message});}
        estimer();
      }
      const test=mesures.get(liste.at(-1).id);
      $('g-sonde').textContent='Comparaison terminée. '+(test?.debit?'Dernière variante · '+n(test.params/1e6)+' M · '+n(test.debit)+' tok/s'+(test.pic?' · pic GPU '+gio(test.pic):'')+' · '+n(liste.at(-1).p.contexte)+' tokens par séquence.':test?.erreur||'');
      const reference=memoireSonde;
      setTimeout(()=>{if(!enCours&&memoireSonde===reference){memoireSonde=null;estimer();}},5000);
    }finally{enCours=false;estimer();}
  };
  const svg=(titre,traits)=>'<svg viewBox="0 0 360 112" role="img" aria-label="'+esc(titre)+'">'+traits+'</svg>';
  function kvTexte(c){
    const h=tetes(c.width),kv=c.attention_config.kv_heads||h;
    return h+' requêtes, '+kv+' mémoires';
  }
  function figures(c){
    const a=c.attention_config,h=tetes(c.width),kv=a.kv_heads||h;
    const page=a.page||256,fen=valeur(a.fenetres,c.etages-1),dist=valeur(a.distantes,c.etages-1);
    const facteur=a.facteur||1;
    const positions=(i,total)=>12+(i+.5)*336/total;
    const points=(nb,y,couleur)=>Array.from({length:nb},(_,i)=>'<circle cx="'+positions(i,nb)+'" cy="'+y+'" r="'+Math.min(6,140/nb)+'" fill="'+couleur+'"/>').join('');
    const chemins=Array.from({length:h},(_,i)=>'<path d="M'+positions(i,h)+' 31 L'+positions(Math.floor(i*kv/h),kv)+' 81" stroke="#6888ad"/>').join('');
    const axe=(y,f)=>Array.from({length:17},(_,i)=>'<path d="M'+(15+i*20.5/f)+' '+y+'v15" stroke="'+(f===1?'#8fcafa':'#75e4ca')+'" stroke-width="2"/>').join('');
    const longueur=Math.max(cible,c.contexte);
    const dense=c.layers*longueur*c.width*4;
    const essayer=(cle,valeurs,courant,unite)=>'<div class="g-essai">'+valeurs.map(v=>'<button type="button" data-essai="'+cle+'" data-val="'+v+'" aria-pressed="'+(courant===v)+'" '+($(cle).disabled?'disabled':'')+'>'+n(v)+' '+unite+'</button>').join('')+'</div>';
    const diviseurs=Array.from({length:h},(_,i)=>i+1).filter(k=>h%k===0);
    return '<p>Les boutons modifient le modèle prévu. Tu peux annuler dans le panneau d’impact.</p><h4>1 · Qui partage la mémoire ?</h4>'+($('kv_heads').disabled?'<p>La base choisie fixe le nombre de têtes KV.</p>':essayer('kv_heads',diviseurs,kv,'KV'))+svg('Les requêtes du haut utilisent les mémoires du bas',chemins+points(h,31,'#8fcafa')+points(kv,81,'#75e4ca')+'<text x="12" y="13">'+h+' requêtes</text><text x="12" y="106">'+kv+' mémoires KV</text>')+
      '<p>Chaque point bleu cherche une information. Les clés permettent de la repérer, les valeurs contiennent ce qu’on relit. Ici, '+n(h/kv)+' requête(s) par mémoire. Le cache représente '+n(100*kv/h)+' % du cache complet. Un partage plus fort peut limiter la diversité de ce que le modèle retient.</p><p class="hint">À '+n(longueur)+' tokens, en BF16 avec historique intégral et une séquence, cela donnerait '+gio(dense*kv/h)+' au lieu de '+gio(dense)+'. Hors poids, fenêtres et compression. Le choix KV est fixé à la création.</p>'+
      '<h4>2 · Quelles parties du texte relire ?</h4>'+(fen?essayer('page',[64,128,256,512],page,'tokens'):'<p>Pour essayer la lecture par pages, applique une proposition avec une cible de 8 192 tokens ou plus.</p>')+'<p>Imagine un pupitre pour le texte récent et des archives pour les extraits plus anciens.</p><button type="button" class="subtle" id="voir-livre">Explorer le livre par étage</button>'+
      '<p>Une page regroupe '+n(page)+' tokens. '+(fen?'Au dernier étage, la fenêtre garde les '+n(fen)+' derniers tokens et peut ajouter '+dist+' pages anciennes, soit jusqu’à '+n(page*dist)+' tokens supplémentaires. Un passage utile peut échapper à la sélection.':'Le dernier étage relit tout le passé. Les pages distantes sont inutiles ici.')+' Une petite page cible mieux un détail. Une grande page conserve ses voisins.</p><p class="hint">Schéma illustratif. INT4 et INT8 arrondissent les valeurs des anciennes pages pour réduire la mémoire en génération. La précision native évite cet arrondi.</p>'+
      '<h4>3 · Comment situer les mots ?</h4>'+essayer('facteur',[1,2,4,8],facteur,'×')+svg('Coordonnées de position avant et après interpolation','<text x="12" y="18">Positions du texte</text>'+axe(27,1)+'<text x="12" y="72">Coordonnées RoPE · divisées par '+n(facteur)+'</text>'+axe(83,facteur))+
      '<p>RoPE fait tourner les représentations selon leur position. Les bases règlent la vitesse de ces rotations. Avec le facteur actuel, la position '+n(c.contexte)+' est représentée par '+n(c.contexte/facteur)+'. En divisant par 4, une plage de 32 768 tient dans 8 192, mais les mots proches deviennent plus difficiles à distinguer.</p><p class="hint">La capacité à lire un texte long se vérifie après apprentissage avec des questions sur le début, le milieu et la fin. Le nombre de positions seul ne la garantit pas.</p>';
  }
  function chemin(c,b){
    const {depart,prochain}=trajet(c,b);
    const sequence=[...new Set([depart||Math.min(cible,2048),prochain,...paliers.filter(v=>v>=2048&&v>depart&&v<=cible)])];
    const cle=b&&cleBase(b);
    const rappel=rappels.get(cle);
    return '<h3>Parcours proposé</h3><div class="g-route">'+sequence.map(v=>'<span class="'+(v===prochain?'actuel':'')+'">'+n(v)+'</span>').join('<i>→</i>')+'<i>→</i><span>SFT</span></div>'+
      '<p class="hint">À chaque palier, entraîne sur de vrais textes longs. Vérifie le rappel et compare la perte sur les mêmes textes courts, puis contrôle le français dans l’audit. Le SFT montre ensuite comment répondre à une consigne. Chaque lancement reste manuel.</p>'+
      (depart&&b&&!b.config.vision?'<div class="guide"><b>Checkpoint · '+n(depart)+' tokens</b><p>Un code est placé successivement au début, au milieu et à la fin du texte. Le modèle doit le restituer.</p>'+btn('g-rappel','Vérifier le rappel de la base')+'<p role="status">'+(rappel?esc(rappel):'Test synthétique facultatif. Un seul exemple par position, sans modification des poids.')+'</p></div>':'');
  }
  $('route-guide').onclick=async e=>{
    if(e.target.id!=='g-rappel')return;
    const c=config(),b=catalog.find(m=>m.id===c.base);
    if(!b)return;
    const cle=cleBase(b);
    if(rappels.get(cle)==='Mesure en cours…')return;
    confirmations.delete(cle);rappels.set(cle,'Mesure en cours…');estimer();
    try{
      const data=await api('guide/sonde?rappel=true',{base:b.id,device:c.device,contexte:b.config.contexte});
      if(data.erreur)throw new Error(data.erreur);
      if(data.every(r=>r.ok))confirmations.add(cle);else confirmations.delete(cle);
      rappels.set(cle,data.map(r=>r.position+' % · '+(r.ok?'retrouvé':'manqué')).join(' / ')+(data.every(r=>r.ok)?' · Vérifie aussi les textes courts.':' · Consolide ce palier avant de l’étendre.'));
    }catch(err){rappels.set(cle,err.message);}
    estimer();
  };
  function impact(c,infos){
    const panneau=$('impact-guide');
    panneau.hidden=!avant||avant.c.mode!==c.mode||avant.c.base!==c.base;
    if(panneau.hidden)return;
    const delta=(x,y)=>y?(x>y?'+':'')+n((x/y-1)*100)+' %':'—';
    const a=avant.c;
    const changements=Object.keys(noms).filter(k=>JSON.stringify(attention.includes(k)?a.attention_config[k]:a[k])!==JSON.stringify(attention.includes(k)?c.attention_config[k]:c[k]));
    const notes=[];
    if(a.experts&&c.experts&&a.experts!==c.experts&&!c.experts_etages&&!a.experts_etages)notes.push('Part moyenne des tokens par expert si le routage est équilibré · '+n(100*Math.min(1,a.top_k/a.experts))+' % → '+n(100*Math.min(1,c.top_k/c.experts))+' %.');
    if(a.experts>0&&a.experts<c.experts&&c.top_k===a.top_k)notes.push('Chaque token garde le même nombre d’experts. Si le routage reste équilibré, chaque expert verra moins d’exemples.');
    if(a.contexte<c.contexte)notes.push('La fenêtre s’allonge. Mesure le rappel des informations éloignées et la qualité sur des phrases courtes.');
    if(a.width!==c.width)notes.push('La taille de nombreuses matrices varie avec le carré de la largeur.');
    if(a.batch!==c.batch)notes.push('Changer le batch change le nombre de tokens vus à chaque pas.');
    if(a.moteur!==c.moteur)notes.push('Changer d’optimiseur modifie la mémoire des mises à jour. Compare la validation sur les mêmes données.');
    htmlSiChange(panneau,'<h2>Impact des changements</h2><p class="hint">'+esc(changements.map(k=>noms[k]).join(' · '))+'</p>'+cartes([['Paramètres',delta(infos.params,avant.infos.params)],['Actifs',delta(infos.actifs,avant.infos.actifs)],['Mémoire estimée',delta(infos.vram,avant.infos.vram)],['Tokens',delta(infos.tokens,avant.infos.tokens)]])+'<p class="hint">'+esc(notes.join(' '))+'</p><div class="actions">'+btn('g-annuler','Annuler')+btn('g-repere','Garder comme référence')+'</div>');
  }
  $('impact-guide').onclick=e=>{
    if(!avant)return;
    if(e.target.id==='g-annuler'){
      const a=avant;avant=null;choix='';enAttente=false;
      verrous.clear();a.verrous.forEach(k=>verrous.add(k));
      reglerAttention(a.c.attention_config);reglerKernels(a.c.kernels);
      const values={};
      for(const k of ['width','layers','etages','experts','vocab','top_k','batch','moteur','lr_auto','lr','checkpointing','liberer','adam8bit','contexte','extension','pas'])values[k]=a.c[k];
      for(const k of dimensionsMoE)values[k]=a.c[k]||[0];
      if(a.c.couches_etages)for(const k of ['couches_etages','experts_etages','top_k_etages'])values[k]=a.c[k];
      regler(values);
    }else if(e.target.id==='g-repere'){avant=null;estimer();}
  };
  function actualiser(c,b,infos){
    const machine=telemetrie?.ressources,g=gpu(c);
    const pref=+$('priorite').value;

    for(const el of $('usages').children)el.setAttribute('aria-pressed',String(+el.dataset.cible===cible));
    htmlSiChange($('etat-machine'),cartes([['Calcul',g?.nom||'CPU'],['VRAM libre',gio(g?.libre)],['RAM disponible',gio(machine?.ram?.libre)],['Disque libre',gio(machine?.disque?.libre)]]));
    const i=+$('g-reglage-0').value,j=+$('g-reglage-1').value;
    texteSiChange($('g-explication'),cible<=2048?'À cette longueur, une attention complète suffit comme point de départ. Les compromis ci-dessus s’appliquent aux cibles plus longues.':'Pour un nouveau modèle, '+[1,4,8][i]+' page(s) distante(s) de '+[128,256,512][i]+' tokens sur les étages supérieurs et '+['cache INT4, partage maximal des clés','cache INT8, partage intermédiaire','cache en précision native, sans partage'][j]+'.');
    htmlSiChange($('route-guide'),chemin(c,b));
    $('g-controles').hidden=!(b&&['resume','finetune'].includes(c.mode)&&!b.config.vision);
    if($('g-controles').dataset.cle!==cleBase(b)){
      $('g-controles').dataset.cle=cleBase(b);
      $('g-court').checked=$('g-fr').checked=$('g-condition').checked=false;
    }
    $('g-validations').hidden=!$('g-condition').checked;
    $('g-etat-test').textContent=confirmations.has(cleBase(b))?'Rappel réussi aux trois positions.':'Rappel à vérifier aux trois positions.';
    $('g-cours').querySelector('summary').textContent='Comprendre le contexte en images · '+kvTexte(c);
    if(pagePlan===1){
      if($('guide-modele').open){
        expliquerPriorite(c,b,infos,pref);
        htmlSiChange($('g-propositions'),comparer(c,b));
      }else propositions=[];
      htmlSiChange($('g-figures'),figures(c));schema(c);
    }
    for(const el of $('g-locks').querySelectorAll('input'))el.checked=verrous.has(el.dataset.lock);
    texteSiChange($('g-nb-verrous'),verrous.size?'Valeurs verrouillées · '+verrous.size:'Réglages à conserver · tout automatique');
    const m=mesures.get(signature(c)),a=c.attention_config,kv=a.kv_heads||tetes(c.width);
    const description=(c.stockage!=='standard'?'Experts INT4 · '+esc(c.stockage)+' · Lion + AdamW':esc(f.moteur.selectedOptions[0]?.textContent||c.moteur))+' · '+esc($('kernel-mode').selectedOptions[0]?.textContent)+' · batch '+n(c.batch);
    const etat=c.stockage==='ram'?'Poids en RAM · sauvegarde toutes les '+n(c.sauvegarde_minutes)+' min en fin de paquet, puis à la fin ou à l’arrêt propre.':c.stockage==='disque'?'Sauvegarde après chaque paquet. Contrôle du débit et de la perte sur un lot témoin.':enAttente?'Les préférences ont changé. Applique une proposition dans Modèle pour les utiliser.':choix===signature(c)?'Proposition appliquée.':'Réglages actuels conservés.';
    htmlSiChange($('performance-guide'),'<div class="guide"><b>'+description+'</b><p>'+etat+'</p><p>'+(m?.debit?n(m.debit)+' tokens/s sur lots synthétiques · '+temps(c.pas*c.batch*c.contexte/m.debit)+' hors validation et sauvegarde.':c.stockage!=='standard'?'Les transferts et les écritures peuvent dominer le temps de calcul. Commence par deux paquets courts.':'Le débit dépend du matériel. Teste les variantes dans Modèle avant de fixer le budget.')+'</p><p>Un pas met à jour les poids. Le batch regroupe les exemples d’un pas. '+(c.checkpointing?'Le recalcul réduit la mémoire utilisée mais ajoute du travail.':'Les activations sont conservées pour accélérer la rétropropagation.')+'</p></div>');
    htmlSiChange($('bilan-guide'),'<div class="guide"><b>Ce qui sera lancé</b><p>'+n(c.contexte)+' tokens par séquence · '+kv+(kv===1?' tête KV':' têtes KV')+' · '+description+'</p><p>'+etat+' Cible de parcours · '+n(cible)+' tokens. Aucun palier supplémentaire ne démarre seul.</p></div>');
    texteSiChange($('g-condition-etat'),verifier(c));
    impact(c,infos);dernier={c,infos,verrous:[...verrous]};
  }
  return {actualiser,verifier,mesure:c=>mesures.get(signature(c)),verrouille:k=>verrous.has(k)};
}
