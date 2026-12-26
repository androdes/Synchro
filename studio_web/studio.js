'use strict';
const $ = id => document.getElementById(id);
const form = $('formation');
const fmt = new Intl.NumberFormat('fr-FR',{maximumFractionDigits:2});
const n = v => v == null || !Number.isFinite(Number(v)) ? '—' : fmt.format(v);
const gio = b => b == null ? '—' : n(b / 1073741824) + ' Gio';
const temps = s => s == null || !Number.isFinite(s) ? '—' : s >= 3600 ? n(s/3600)+' h' : s >= 60 ? n(s/60)+' min' : n(s)+' s';
const esc = v => String(v ?? '').replace(/[&<>"']/g,x=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[x]));
let catalog = [], presets = {}, telemetrie = null, conversation = [];
let modeleSignature = '', graphiqueSignature = '', ficheSequence = 0, ficheTimer;
let presetActif = null;
let contexteHote = {distant:false};
const masques = new Set();
const palettes = ['#9ae3c1','#89b9ff','#e1b4ff','#f2ca89','#ff9e94','#b4d77e'];

async function api(url, data) {
  const reponse = await fetch('/api/'+url, data === undefined ? {} : {
    method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(data)
  });
  const result = await reponse.json();
  if (!reponse.ok) {
    throw new Error(Array.isArray(result.detail) ? result.detail.map(d=>d.loc.at(-1)+' · '+d.msg).join(' / ') : result.detail || reponse.statusText);
  }
  return result;
}
function message(e) {
  $('erreur').hidden = !e;
  $('erreur').textContent = e ? (e.message || e) : '';
}
function action(id, fn) {
  $(id).onclick = async () => {
    const bouton = $(id);
    bouton.disabled = true;
    message('');
    try { await fn(); } catch(e) { message(e); }
    finally {
      bouton.disabled = bouton.hasAttribute('data-bloque-int4');
      if(bouton.disabled)bouton.dataset.bloqueInt4='false';
    }
  };
}
function htmlSiChange(el, txt) { if (el.dataset.contenu !== txt) {el.innerHTML=txt;el.dataset.contenu=txt;} }
function texteSiChange(el, txt) { if (el.textContent !== txt) el.textContent = txt; }
function tiles(values) {return values.map(([k,v])=>'<article><small>'+esc(k)+'</small><strong>'+esc(v)+'</strong></article>').join('');}
function modeleActif(){ if(pageActive())throw new Error(limiteINT4); if (!$('models').value) throw new Error('Choisis un checkpoint dans l’en-tête.'); return $('models').value; }
const champs = {
  layers:['Couches',8,1,128,1,'Chaque couche ajoute un bloc d’attention et de transformation. Plus de profondeur augmente le calcul et les activations à mémoriser.'],
  width:['Largeur',256,8,4096,8,'Dimension interne des représentations. Le coût des projections et des experts augmente approximativement avec le carré de la largeur.'],
  etages:['Étages',2,1,32,1,'Le réglage de rétropropagation détermine quels étages apprennent ensemble. Les workers distants utilisent des pertes locales.'],
  experts:['Experts MoE',8,0,128,1,'Nombre de MLP spécialisés disponibles par couche. Les poids augmentent avec ce nombre. Zéro sélectionne un bloc dense.'],
  top_k:['Top-K commun',2,1,128,1,'Nombre d’experts routés par token en profil uniforme. Les profils par étage affichent un champ Top-K dans chaque fiche.'],
  vocab:['Vocabulaire',8192,128,262144,128,'Nombre de tokens du BPE. La matrice des embeddings sert aussi à la prédiction du prochain token.'],
  contexte:['Contexte (tokens)',512,8,1048576,8,'Fenêtre de tokens du modèle. Un contexte plus long augmente les activations et le coût de l’attention.'],
  batch:['Taille du batch',4,1,1024,1,'Séquences calculées ensemble. Un lot plus grand augmente le débit potentiel et le pic VRAM.'],
  lr:['Taux d’apprentissage',.0003,.000001,1,.000001,'Amplitude des mises à jour AdamW. En fine-tuning, un petit pas protège les capacités héritées.'],
  pas:['Pas',2000,1,10000000,1,'Nombre de mises à jour demandées pour cette phase. Le budget tokens varie avec le remplissage des lots.'],
  report:['Validation tous les N pas',50,1,10000,1,'Fréquence de mesure et de sauvegarde. Une validation fréquente ralentit le débit global.'],
  refresh:['Taille des paquets',10,1,10000,1,'Nombre de lots traités par paquet. Un paquet long amortit le réseau, mais augmente les activations intermédiaires et le délai d’arrêt.'],
  cout_h:['Coût actif ($/h)',0,0,100,.001,'Tarif horaire de calcul, disque actif inclus. Le coût affiché exclut le trafic et les heures à l’arrêt.']
};
const options = {
  porte_contexte:['Contexte adaptatif',false,'Chaque étage après E0 apprend à doser le contexte initial. Valeur de départ 0,5. Étages locaux uniquement.'],
  partage:['Expert partagé',true,'Un MLP supplémentaire traite tous les tokens. Il ajoute des paramètres communs à côté des experts spécialisés.'],
  adam8bit:['AdamW 8 bits',false,'Stocke les moments de l’optimiseur en 8 bits sur CUDA. Réduit la mémoire d’entraînement. Incompatible avec l’offload local.'],
  checkpointing:['Gradient checkpointing',true,'Recalcule une partie des activations au backward. Économise la VRAM en échange de calcul supplémentaire.'],
  compile:['Compiler le modèle (torch.compile)',false,'Fusionne des opérations CUDA de l’attention et des experts. +20 à +40 % est un objectif à mesurer. La compilation du premier lot peut prendre 1 à 2 minutes ou davantage selon les formes, le GPU et le cache.'],
  prefetch:['Précharger les lots',true,'Prépare trois paquets en RAM, dans la limite de 48 lots et du budget mémoire disponible. Deux transferts CUDA peuvent prendre de l’avance.'],
  offload:['Offload RAM',false,'Ne garde sur le GPU que l’étage actif et les composants communs. Les transferts CPU/GPU ralentissent les paquets.'],
  vision:['Vision SigLIP',false,'Convertit une image en 196 patchs. Un projecteur entraînable les transforme en embeddings pour les positions [IMG].'],
  geler_llm:['Geler le LLM',false,'Entraîne uniquement le projecteur en alignement vision. Le texte pré-entraîné conserve ses poids.'],
  extension:['Étendre RoPE',false,'En reprise ou en fine-tuning, autorise une fenêtre supérieure à celle du checkpoint. La qualité à longue distance reste à évaluer.']
};
function expliquer(t, description){ $('explain-title').textContent=t; $('explain-body').textContent=description; }
function aide(el,t,d){
  el.addEventListener('mouseenter',()=>expliquer(t,d));
  el.addEventListener('focusin',()=>expliquer(t,d));
}
for (const [i,[nom,[lib,val,min,max,step,doc]]] of Object.entries(champs).entries()) {
  const lab=document.createElement('label');
  lab.className='controls';
  lab.innerHTML='<span>'+esc(lib)+(i<8?' <output>'+n(val)+'</output>':'')+'</span><input aria-label="'+esc(lib)+'" name="'+nom+'" type="'+(i<8&&nom!=='contexte'?'range':'number')+'" value="'+val+'" min="'+min+'" max="'+max+'" step="'+(nom==='lr'?'any':step)+'">';
  if(nom==='contexte'){
    const exact=lab.querySelector('input');
    const curseur=document.createElement('input');
    curseur.type='range';curseur.min=3;curseur.max=20;curseur.step=1;
    curseur.id='contexte-palier';curseur.setAttribute('aria-label','Palier de contexte en tokens');
    lab.htmlFor=curseur.id;
    lab.querySelector('output').replaceWith(exact);
    lab.append(curseur);
    curseur.oninput=e=>{
      e.stopPropagation();
      exact.value=2**Number(curseur.value);
      exact.dispatchEvent(new Event('input',{bubbles:true}));
    };
  }
  $(i<7?'architecture':'optimisation').append(lab);
  aide(lab,lib,doc);
}
for (const [nom,[lib,actif,doc]] of Object.entries(options)){
  const lab=document.createElement('label');lab.className='check';lab.innerHTML='<input name="'+nom+'" type="checkbox" '+(actif?'checked':'')+'>'+esc(lib);
  if(nom==='compile'||nom==='prefetch')lab.title=doc;
  $(nom==='porte_contexte'?'reinjection':'options').append(lab);aide(lab,lib,doc);
}
const valeursAttention={kv_heads:0,bases:[],fenetres:[],distantes:[],page:256,facteur:1,bits:0,cpu:false,groupe:false};
function reglerAttention(c={}){
  for(const [k,v] of Object.entries(valeursAttention)){
    const x=c?.[k]??v;
    if(typeof v==='boolean')$(k).checked=x;
    else $(k).value=Array.isArray(v)?x.join(', '):x;
  }
}
function lireAttention(){
  const c={};
  for(const [k,v] of Object.entries(valeursAttention)){
    const x=$(k).value.trim();
    const valeur=Array.isArray(v)?(x?x.split(/[, ]+/).map(Number):[]):typeof v==='boolean'?$(k).checked:Number(x);
    if(JSON.stringify(valeur)!==JSON.stringify(v))c[k]=valeur;
  }
  return c;
}
$('profil-long').onclick=()=>{
  const nb=+form.elements.etages.value;
  $('fenetres').value=Array.from({length:nb},(_,i)=>Math.min(32768,2048*2**i)).join(', ');
  $('distantes').value=Array.from({length:nb},(_,i)=>i>=Math.floor(nb/2)?4:0).join(', ');
  estimer();
};
$('palier-long').onclick=()=>{
  const c=config(), palier=[2048,8192,32768,131072,524288,1048576].find(x=>x>c.contexte);
  if(!palier)return;
  if(c.mode!=='nouveau'){
    form.elements.extension.checked=true;
    appliquerBase();
    $('facteur').value=Number($('facteur').value)*palier/c.contexte;
  }
  form.elements.contexte.value=palier;
  estimer();
};
$('reset-long').onclick=()=>{
  const kv_heads=+$('kv_heads').value,groupe=$('groupe').checked;
  reglerAttention({kv_heads:$('kv_heads').disabled?kv_heads:0,groupe});estimer();
};
document.querySelectorAll('[data-moteur]').forEach(btn=>btn.onclick=()=>{
  const m=btn.dataset.moteur, capacite=m==='hybride4', f=form.elements;
  f.moteur.value=m;f.liberer.checked=true;f.checkpointing.checked=capacite;
  f.adam8bit.checked=m!=='adamw'&&!f.offload.checked&&f.device.value.startsWith('cuda');
  f.prefixe_bits.value=capacite?'4':'0';$('groupe').checked=true;estimer();
});
const explicationsKernels={
  standard:'Garde les opérations habituelles et les options de compilation choisies. Utilise ce mode comme référence.',
  optimise:'Utilise les kernels cochés sur les formes compatibles, sans les chronométrer. Le premier lot peut prendre plus de temps pendant la compilation.',
  adaptatif:'Au premier passage, compare les temps de calcul par forme et par étage. Les choix sont conservés sur cette machine. Lion INT4 teste plusieurs tailles de blocs sur des copies temporaires.',
  experimental:'Refait les mesures au démarrage puis réévalue un choix tous les 64 paquets. Les mesures peuvent provoquer de courtes pauses et consommer davantage de VRAM.'
};
const casesKernels=[...document.querySelectorAll('[data-kernel]')];
function reglerKernels(k){
  $('kernel-mode').value=k?.mode||'auto';
  $('kernel-scheduler').checked=!!k?.ordonnanceur;
  casesKernels.forEach(e=>e.checked=k?.operations?.includes(e.dataset.kernel)??true);
}
const jury=creerJury();
const atelierCorpus=creerAtelierCorpus();
let experienceGradient=null,recitsActifs=false;
$('recits-libre').onclick=()=>{recitsActifs=false;form.dispatchEvent(new Event('input',{bubbles:true}));};
function mixRecits(p){return 'Thomslionel/french_stories:default:text=55, rayml/french_gutenberg:default:content=15, HuggingFaceFW/fineweb-2:fra_Latn:text='+(20-p)+', wikimedia/wikipedia:20231101.fr:text=10';}

$('profondeur').innerHTML='<option value="-1">Automatique · global si compatible</option><option value="1">Local · un étage</option><option value="0">Global · tous les étages</option>'+Array.from({length:31},(_,i)=>'<option value="'+(i+2)+'">Hybride · groupes de '+(i+2)+'</option>').join('');
$('gradient-libre').onclick=()=>{experienceGradient=null;$('gradient-protocole').hidden=true;form.dispatchEvent(new Event('input',{bubbles:true}));};
function config(){
  const o = {gpu_aux:choixAux()};
  for (const e of form.elements) if(e.name) o[e.name] = e.type==='checkbox'?e.checked:e.type==='number'||e.type==='range'?Number(e.value):e.value;
  for (const elem of document.querySelectorAll('.source[hidden] [name]')) {
    o[elem.name] = elem.type==='checkbox' ? false : elem.type==='number' ? 0 : '';
  }
  if(o.mode==='coudre'){
    o.couture=true;
    o.mode='resume';
  }
  // Le moteur paginé reprend par volume et dossier.
  if(['resume','ajouter_etage'].includes(o.mode)&&o.reprise_pages&&o.stockage!=='standard'){
    o.mode='nouveau';o.base='';
  }
  const autoGPU=telemetrie?.ressources?.gpu?.find(g=>'cuda:'+g.index===o.device)?.triton&&!o.workers.trim()&&!o.compile;
  const modeGPU=$('kernel-mode').value==='auto'?(autoGPU?'adaptatif':'standard'):$('kernel-mode').value;
  o.kernels={mode:modeGPU,operations:casesKernels.filter(e=>e.checked).map(e=>e.dataset.kernel),
    ordonnanceur:modeGPU!=='standard'&&$('kernel-scheduler').checked};
  o.attention_config=lireAttention();
  o.prefixe_bits=Number(o.prefixe_bits);
  o.profondeur=Number(o.profondeur??1);
  if(recitsActifs)o.recits=+$("part-recits").value;
  if(experienceGradient)o.experience=experienceGradient;
  if(o.moteur.startsWith('lion'))o.adam8bit=false;
  o.streaming = Boolean(o.streaming);
  o.cycle_sft_passages = o.etage_actif==='cycle-sft'
    ? Number($('pas-sft-passage').value) : null;
  o.cycle_memes_lots = o.mode==='resume'&&o.etage_actif==='cycle-rejeu';
  o.cycle_etages = o.cycle_memes_lots||(o.mode==='resume'&&o.etage_actif==='cycle');
  const cycle=o.cycle_etages||o.cycle_sft_passages!==null;
  const mode=$('mode-consolidation').value;
  $('reglage-consolidation').hidden=!cycle;
  $('hors-cycle').hidden=cycle;
  $('consolidation-manuelle').hidden=form.elements.consolidation.disabled=!cycle||mode!=='manuel';
  if(!cycle||mode==='auto')o.consolidation=null;
  else if(mode==='non')o.consolidation=0;
  o.etage_actif = o.cycle_etages||o.cycle_sft_passages!==null?-1:Number(o.etage_actif ?? -1);
  const fixe=catalog.find(m=>m.id===o.base)?.config;
  if(fixe&&['resume','finetune','ajouter_etage','greffe'].includes(o.mode)){
    o.vocab=fixe.vocab;
    if(!o.extension&&o.mode!=='greffe')o.contexte=fixe.contexte;
  }
  const source=o.mode==='greffe'?catalog.find(m=>m.id===o.base):null;
  if(source)for(const k of ['width','vocab','top_k','partage'])o[k]=source.config[k];
  for(const k of dimensionsMoE)o[k]=[+$(k).value];
  if($('profil-etages').value!=='uniforme'){
    for(const cle of ['couches_etages','experts_etages','top_k_etages',...dimensionsMoE])
      o[cle]=[...$('editeur-etages').querySelectorAll('[data-profil="'+cle+'"]')].map(e=>Number(e.value));
    if(o.couches_etages.length){
      o.layers=o.couches_etages.reduce((s,n)=>s+n,0);
      o.experts=Math.max(...o.experts_etages);
    }
  }
  for(const k of dimensionsMoE)if(!o[k].some(Boolean))delete o[k];
  for(const k of ['pas','batch'])if(form.elements[k].dataset.origine!==undefined)o[k]=+form.elements[k].dataset.origine;
  const heritage=o.stockage!=='standard'&&espacesPages[o.volume_pages]?.reprises[o.reprise_pages]?.config;
  if(heritage)o.precision_experts=heritage.precision_experts||'int4';
  if(o.stockage==='standard')delete o.precision_experts;
  configurerConstruction(o);
  planifierLong(o);
  const origine=o.reprise_pages?espacesPages[o.volume_pages]?.reprises[o.reprise_pages]?.config:o.mode!=='nouveau'?fixe:null;
  if(origine)o.contexte_direct=origine.contexte_direct??true;
  if(!o.contexte_direct)o.porte_contexte=false;
  if(o.profondeur===-1){
    const local=o.workers.trim()||o.offload||o.vision||o.geler_llm||o.etage_actif!==-1||cycle||
      o.construction_int4||['greffe','ajouter_etage'].includes(o.mode);
    o.profondeur=local?1:0;
  }
  if(!globalInt4(o))o.placement_global='auto';
  if(o.profondeur===1)o.auxiliaire=0;
  if(o.profondeur<2||o.profondeur>=o.etages)o.rotation=false;
  if($("jury-auto").checked&&o.etages>=2&&!o.vision&&!o.workers.trim())o.collectif=jury.options();
  if(dossierChoisi)Object.assign(o,donneesChoisies());
  else if(estSft(o)){o.recits=null;o.experience=null;}
  else if($('corpus-on').checked){
    o.atelier_corpus=atelierCorpus.lire(o);
    if(o.hf_dataset)o.streaming=true;
  }
  if(o.recits!=null)o.hf_dataset=mixRecits(o.recits);
  if(!estSft(o))efficacite.lire(o);
  return o;
}
// A deliberate local selection takes precedence over a checkpoint recipe.
let dossierChoisi='';
function conserverDossier(chemin){
  dossierChoisi=chemin.trim();
  $('corpus-choix').hidden=!dossierChoisi;
  if(typeof pagePlan!=='undefined'&&pagePlan===2)$('titre-etape').textContent=dossierChoisi?'Données sélectionnées':'Définir les exemples à apprendre';
  $('corpus-chemin').textContent=dossierChoisi;
  const parties=dossierChoisi.split(/[\\/]/).filter(Boolean);
  $('corpus-nom-actif').textContent=parties.at(-3)==='pret'?parties.slice(-2).join(' · '):parties.at(-1)||'';
  $('corpus-confirme').hidden=!dossierChoisi;
  $('donnees-libres').hidden=!!dossierChoisi||recitsActifs;
  afficherEffectifs();

  $('source').disabled=!!dossierChoisi;
  form.elements.data.readOnly=!!dossierChoisi;
  if(dossierChoisi)sessionStorage.setItem('synchro.corpus.local',dossierChoisi);
  else sessionStorage.removeItem('synchro.corpus.local');
}
let exportsConnus=[];
function afficherEffectifs(){
  const choix=exportsConnus.find(x=>x.chemin===dossierChoisi);
  $('corpus-effectifs').hidden=!choix;
  if(!choix)return;
  $('corpus-nom-actif').textContent=choix.depot||choix.export.split('/').join(' · ');
  $('corpus-ntrain').textContent=n(choix.documents.train);
  $('corpus-nval').textContent=n(choix.documents.validation);
}
function donneesChoisies(){
  return {data:dossierChoisi,train_file:'',val_file:'',hf_dataset:'',hf_config:'',
    streaming:false,recits:null,experience:null,
    atelier_corpus:{packing:true,dedup:true,langue:'toutes',unite:'tokens',recycler:true,etages:{}}};
}
function utiliserDossier(chemin){
  conserverDossier(chemin);
  regler(donneesChoisies());
}
function verifierDossier(c){
  if(dossierChoisi&&(c.data!==dossierChoisi||c.hf_dataset||c.train_file||c.val_file||
      c.recits!=null||c.experience||Object.keys(c.atelier_corpus?.etages||{}).length||c.cycle_memes_lots||c.cycle_sft_passages!=null||
      c.vision||c.mode==='finetune'||(c.mode==='resume'&&estSft(c))||c.reprise_pages||c.parcours_int4))
    throw Error('La source ne correspond plus au corpus choisi. Vérifie les données ou clique sur « Changer de source ».');
}
$('corpus-liberer').onclick=()=>{conserverDossier('');if(estSft(config()))regler(sourceSftVide());allerEtape(2);};
form.elements.data.addEventListener('change',()=>{
  if($('source').value==='data'&&!estSft(config())&&form.elements.data.value.trim()){
    form.elements.data.value=form.elements.data.value.trim();
    conserverDossier(form.elements.data.value);
  }
});
function source(valeur) {
  if(dossierChoisi)valeur='data';
  $('source').value=valeur;
  document.querySelectorAll('[data-source]').forEach(e=>e.hidden=e.dataset.source!==valeur);
}
let cleApercu='';
function optionsApercu(c){
  if(c.atelier_corpus)c={...c,hf_dataset:c.atelier_corpus.etages[$('corpus-stage').value]||c.hf_dataset,tirage:$('corpus-random').checked};
  return Object.fromEntries(['atelier_corpus','tirage','hf_dataset','hf_config','hf_split','text_field','hf_rows','streaming','seed'].map(k=>[k,c[k]]));
}
function verifierApercu(c){
  const cle=JSON.stringify(optionsApercu(c));
  if(cle===cleApercu)return;
  cleApercu=cle;
  $('hf-extraits').replaceChildren();
  $('hf-apercu-etat').textContent='';
}
action('hf-apercu',async()=>{
  const c=config(), options=optionsApercu(c);
  if(!c.hf_dataset.trim())throw new Error('Choisis une source Hugging Face.');
  if(!form.elements.seed.reportValidity())return;
  verifierApercu(c);
  const cle=cleApercu, etat=$('hf-apercu-etat');
  $('hf-extraits').replaceChildren();
  etat.textContent='Lecture sur la machine active…';
  try{
    const r=await api('hf/apercu',options);
    if(cle!==cleApercu)return;
    etat.textContent='Graine '+r.seed+' · '+r.extraits.length+' documents · '+
      (c.atelier_corpus?'Échantillon avant tokenisation · '+r.retenus+' retenus · rejets '+(Object.entries(r.rejets).map(([k,v])=>k+' '+v).join(', ')||'aucun'):r.flux?'Flux d’entraînement, après mise à part d’un document sur dix par source pour la validation.':'Avant séparation entraînement / validation.');
    for(const [i,e] of r.extraits.entries()){
      const bloc=document.createElement('details');
      bloc.open=i===0;
      const titre=document.createElement('summary'), texte=document.createElement('p'), hash=document.createElement('small');
      titre.textContent=(i+1)+' · '+e.source+' · '+n(e.taille)+' caractères'+(e.score!=null?' · score '+e.score+'/100':'')+(e.langue?' · '+e.langue+' '+(e.motif||''):'');
      texte.textContent=e.texte+(e.taille>480?'…':'');
      hash.textContent='SHA-256 du document · '+e.sha256;
      bloc.append(titre,texte,hash);
      $('hf-extraits').append(bloc);
    }
  }catch(e){if(cle===cleApercu)etat.textContent=e.message;}
});
const dimensionsMoE=['largeurs_experts','largeurs_partages'];
const tailleMoE=(c,k,i)=>c?.[k]?.[i]??c?.[k]?.[0]??0;
function profilsEtages(c){
  const base=Math.floor(c.layers/c.etages), reste=c.layers%c.etages;
  return Array.from({length:c.etages},(_,i)=>({
    largeurs_experts:tailleMoE(c,'largeurs_experts',i),largeurs_partages:tailleMoE(c,'largeurs_partages',i),
    couches:c.couches_etages?.[i]??(base+Number(i<reste)),
    experts:c.experts_etages?.[i]??c.experts,
    top_k:c.top_k_etages?.[i]??c.top_k
  }));
}

function creerPyramide(c){
  const part=(c.layers-c.etages)/(c.etages*(c.etages+1)/2);
  const couches=Array.from({length:c.etages},(_,i)=>1+Math.floor((i+1)*part));
  let reste=c.layers-couches.reduce((s,n)=>s+n,0);
  for(let i=c.etages-1;i>=0&&reste>0;i--,reste--)couches[i]++;
  const experts=couches.map((_,i)=>c.experts?
    Math.max(Math.min(c.experts,c.top_k),Math.round(c.experts*Math.min(1,2**(i-c.etages+2)))):0);
  return {couches_etages:couches,experts_etages:experts};
}

function afficherEditeurEtages(profil, ferme=false, prefixe=[]){
  const select=$('profil-etages'), editeur=$('editeur-etages');
  if(prefixe.length)select.value='pyramidal';
  select.disabled=ferme||Boolean(prefixe.length);
  const c={layers:+form.elements.layers.value,etages:+form.elements.etages.value,
    experts:+form.elements.experts.value,top_k:+form.elements.top_k.value};
  const personnalisable=select.value!=='uniforme';
  editeur.hidden=!personnalisable;
  form.elements.layers.disabled=ferme||personnalisable;
  form.elements.experts.disabled=ferme||personnalisable;
  form.elements.top_k.disabled=ferme||personnalisable||form.elements.mode.value==='greffe'||form.elements.mode.value==='ajouter_etage';
  if(!personnalisable){
    editeur.replaceChildren();
    delete editeur.dataset.contenu;
    return;
  }
  const initial={...c,layers:Math.max(c.layers,c.etages)};
  if(select.value==='decroissant'){
    initial.layers=20;initial.etages=5;
    form.elements.layers.value=20;form.elements.etages.value=5;
    initial.couches_etages=[6,5,4,3,2];
    select.value='personnalise';
  }
  const valeurs=profilsEtages(select.value==='pyramidal'&&!profil?{...initial,...creerPyramide(initial)}:initial);
  for(const [i,valeur] of valeurs.entries()){
    for(const k of dimensionsMoE)valeur[k]=profil?.[k]?.[i]??(profil?.[k]?.length===1?profil[k][0]:+$(k).value);
    valeur.couches=profil?.couches_etages?.[i]??valeur.couches;
    valeur.experts=profil?.experts_etages?.[i]??valeur.experts;
    valeur.top_k=profil?.top_k_etages?.[i]??Math.min(valeur.top_k,valeur.experts||valeur.top_k);
  }
  for(const [i,valeur] of prefixe.entries())valeurs[i]=valeur;
  delete editeur.dataset.contenu;
  htmlSiChange(editeur,valeurs.map(({couches,experts,top_k},i)=>{
    const verrou=ferme||i<prefixe.length;
    return '<fieldset><legend>Étage '+i+(i<prefixe.length?' · conservé':'')+'</legend>'+
      '<label>Couches<input type="number" min="1" max="128" required value="'+couches+
      '" data-profil="couches_etages" '+(verrou?'disabled':'')+'></label>'+
      '<label>Experts<input type="number" min="0" max="128" required value="'+experts+
      '" data-profil="experts_etages" '+(verrou?'disabled':'')+'></label>'+
      '<label>Top-K<input type="number" min="1" max="128" required value="'+top_k+
      '" data-profil="top_k_etages" '+(verrou?'disabled':'')+'></label>'+
      dimensionsMoE.map((k,j)=>'<label>'+(j?'Largeur partagée':'Largeur spécialiste')+'<input type="number" min="0" max="65536" required value="'+valeurs[i][k]+'" data-profil="'+k+'" '+(verrou?'disabled':'')+'></label>').join('')+'</fieldset>';
  }).join(''));
}

function quitterPages(){
  if(!$('reprise-pages').value)return;
  $('reprise-pages').value='';
  $('long-actif').checked=false;
  if($('base').selectedOptions[0]?.dataset.int4)$('base').value='';
  $('stockage').value='standard';
  $('etage-actif').value='-1';
  $('reprise-annuler').hidden=true;
}
function regler(values){
  if(values.mode==='finetune'&&!values.data&&!values.train_file&&!values.hf_dataset)values={...sourceSftVide(),...values};
  if(dossierChoisi && (values.mode || 'hf_dataset' in values || 'data' in values || values.train_file)){
    values={...values,...donneesChoisies()};
  }
  if(values.mode){
    efficacite.restaurer(values.efficacite);
    form.elements.contexte_direct.checked=values.contexte_direct??true;
    recitsActifs=values.recits!=null;
    $('part-recits').value=values.recits??2;
    experienceGradient=values.experience||null;
    $('profondeur').value=values.profondeur??-1;
    $('placement-global').value=values.placement_global??'auto';
    $('auxiliaire').value=values.auxiliaire??0;
    $('rotation').checked=!!values.rotation;
  }
  if(values.mode||"collectif" in values)jury.restaurer(values.collectif);
  if(values.mode||"atelier_corpus" in values)atelierCorpus.restaurer(values.atelier_corpus);
  if(values.mode&&!values.reprise_pages)quitterPages();
  for(const k of dimensionsMoE)if(k in values||values.mode)$(k).value=values[k]?.[0]??0;
  if(values.mode){
    reglerAttention(values.attention_config);
    reglerKernels(values.kernels);
    form.elements.moteur.value=values.moteur||'adamw';
    form.elements.prefixe_bits.value=values.prefixe_bits||0;
    form.elements.liberer.checked=!!values.liberer;
    $('kv_heads').dataset.base='';
  }
  if('consolidation' in values||'mode' in values){
    const pas=values.consolidation;
    $('mode-consolidation').value=pas>0?'manuel':pas===0&&(values.etage_actif==='cycle'||values.etage_actif==='cycle-rejeu'||values.etage_actif==='cycle-sft')?'non':'auto';
    form.elements.controleur_auto.checked=values.controleur_auto??false;
  }
  for(const [k,v] of Object.entries(values)){
    const e=form.elements[k]; if (!e) continue;
    if(k==='etage_actif'||(k==='consolidation'&&!v))continue;
    if(e.type==='checkbox') e.checked=Boolean(v);else e.value=v;
  }
  if(['layers','etages','experts','couches_etages','experts_etages','top_k_etages'].some(k=>k in values)){
    $('profil-etages').value=values.couches_etages||values.experts_etages||values.top_k_etages||dimensionsMoE.some(k=>values[k]?.length>1)?'personnalise':'uniforme';
    afficherEditeurEtages(values.couches_etages||values.experts_etages||values.top_k_etages||dimensionsMoE.some(k=>values[k]?.length>1)?values:null);
  }
  if(values.mode||'cycle_sft_passages' in values)$('pas-sft-passage').value=values.cycle_sft_passages||1;
  if (values.hf_dataset) source('hf');
  else if (values.train_file&&!values.data) source('fichiers');
  else if ('data' in values) source('data');
  else if ('hf_dataset' in values) source(values.hf_dataset?'hf':'fichiers');
  appliquerBase();
  if ('etage_actif' in values){
    const choix=$('etage-actif');
    if([...choix.options].some(o=>o.value===String(values.etage_actif)))choix.value=values.etage_actif;
  }
  estimer();
}
function filtrerBases(){
  for(const opt of $('base').options)if(opt.dataset.int4)opt.disabled=!['resume','ajouter_etage','coudre'].includes(form.elements.mode.value);
}
function appliquerBase(){
  filtrerBases();
  const mode=form.elements.mode.value;
  const int4=['resume','ajouter_etage','coudre'].includes(mode)&&$('reprise-pages').value&&$('stockage').value!=='standard';
  const b=int4?null:catalog.find(r=>r.id===form.elements.base.value);
  const reprise=(mode==='resume'||mode==='coudre'||mode==='finetune')&&b, greffe=mode==='greffe'&&b;
  const ajout=mode==='ajouter_etage'&&b;
  const cle=mode!=='nouveau'&&b?b.id:'';
  if($('kv_heads').dataset.base!==cle){
    if(cle)reglerAttention(b.config.attention_config);
    $('kv_heads').dataset.base=cle;
  }
  $('kv_heads').disabled=!!cle||!!int4;
  $('recette-reprise-info').hidden=mode!=='resume'||!b;
  $('greffe-info').hidden=mode!=='greffe';
  $('ajout-etage-info').hidden=!!int4||mode!=='ajouter_etage';
  form.elements.extension.disabled=mode==='coudre'||mode==='greffe'||mode==='ajouter_etage';
  if(form.elements.extension.disabled)form.elements.extension.checked=false;
  const porte=form.elements.porte_contexte;
  porte.disabled=Boolean(ajout||(reprise&&b.config.porte_contexte));
  if(porte.disabled)porte.checked=Boolean(b.config.porte_contexte);
  const extension=form.elements.extension.checked;
  for(const [k,n] of Object.entries({layers:'layers',width:'width',etages:'etages',experts:'experts',top_k:'top_k',partage:'partage',vocab:'vocab',contexte:'contexte'})){
    const e=form.elements[k];
    e.disabled=Boolean(reprise && (k!=='contexte'||!extension)||
      greffe&&['width','top_k','partage','vocab'].includes(k)||
      ajout&&['width','top_k','partage','vocab','contexte','etages'].includes(k));
    if(e.disabled) { if(e.type==='checkbox')e.checked=b.config[n];else e.value=b.config[n]; }
  }
  if(reprise && extension && +form.elements.contexte.value <= b.config.contexte)
    form.elements.contexte.value=Math.min(1048576,b.config.contexte*2);
  form.elements.base.disabled=form.elements.mode.value==='nouveau';
  const editeur=$('editeur-etages');
  if(reprise)for(const k of dimensionsMoE)$(k).value=tailleMoE(b.config,k,0);
  if(ajout){
    const prefixe=profilsEtages(b.config), precedent=editeur.dataset.baseAjout===b.id?config():null;
    if(prefixe.length<32){
      form.elements.etages.value=prefixe.length+1;
      const dernier=prefixe.at(-1);
      afficherEditeurEtages(precedent||{
        couches_etages:[...prefixe.map(p=>p.couches),dernier.couches],
        experts_etages:[...prefixe.map(p=>p.experts),dernier.experts],
        top_k_etages:[...prefixe.map(p=>p.top_k),dernier.top_k]
      },false,prefixe);
    }else{
      $('profil-etages').value='pyramidal';
      afficherEditeurEtages(b.config,true);
    }
    editeur.dataset.baseAjout=b.id;
  }else if(greffe){
    const c=config();
    form.elements.contexte.value=Math.max(c.contexte,b.config.contexte);
    afficherEditeurEtages(c,false,[profilsEtages(b.config)[0]]);
  }else if(reprise){
    $('profil-etages').value=b.config.couches_etages||b.config.experts_etages||b.config.top_k_etages||dimensionsMoE.some(k=>b.config[k]?.length>1)?'personnalise':'uniforme';
    afficherEditeurEtages(b.config,true);
  }else if(int4){
    const arch=espacesPages[$('volume-pages').value]?.reprises[$('reprise-pages').value]?.config;
    afficherEditeurEtages(arch,true);
  }else if($('profil-etages').disabled||!$('editeur-etages').children.length){
    afficherEditeurEtages(null);
  }else{
    form.elements.layers.disabled=form.elements.experts.disabled=form.elements.top_k.disabled=$('profil-etages').value!=='uniforme';
  }
  if(int4){
    for(const k of ['layers','width','etages','experts','top_k','partage','vocab','contexte','porte_contexte'])form.elements[k].disabled=true;
    $('profil-etages').disabled=true;
    for(const e of editeur.querySelectorAll('input'))e.disabled=true;
  }
  if(!ajout)delete editeur.dataset.baseAjout;
  actualiserEtagesActifs();
}

function actualiserEtagesActifs(){
  const choix=$('etage-actif'), precedent=choix.value;
  const nombre=Number(form.elements.etages.value);
  const pagine=$('stockage').value!=='standard';
  const options=[new Option(pagine?'Tous les étages · par paquet':'Tous les étages simultanés (standard)',-1)];
  const extension=pagine&&$('reprise-pages').value&&form.elements.mode.value==='ajouter_etage';
  choix.closest('label').hidden=!!extension;
  if(extension){
    choix.replaceChildren(new Option('E'+nombre,'ajout-int4'));
    choix.disabled=true;
    return;
  }
  const greffe=form.elements.mode.value==='greffe';
  const base=catalog.find(m=>m.id===form.elements.base.value);
  choix.disabled=['ajouter_etage','coudre'].includes(form.elements.mode.value);
  if(form.elements.mode.value==='ajouter_etage'&&base&&base.config.etages<32){
    choix.replaceChildren(new Option('Séquentiel · nouvel étage E'+(nombre-1),nombre-1));
    choix.value=String(nombre-1);
    return;
  }
  if(form.elements.mode.value==='resume'&&nombre>1&&base&&base.type!=='Fine-tuné'&&!base.config.vision&&base.checkpoint!=='manifest.json'){
    options.push(new Option('Cycle automatique E0 → E'+(nombre-1),'cycle'));
    options.push(new Option('Cycle automatique E0 → E'+(nombre-1)+' · mêmes lots','cycle-rejeu'));
  }
  if(nombre>1&&base&&!base.config.vision&&base.checkpoint!=='manifest.json'&&
     (form.elements.mode.value==='finetune'||form.elements.mode.value==='resume'&&base.type==='Fine-tuné')){
    options.push(new Option('Cycle SFT automatique E0 → E'+(nombre-1)+' · mêmes lots','cycle-sft'));
  }
  for(let i=0;i<nombre;i++){
    const option=new Option('Séquentiel · Étage '+i,i);
    option.disabled=greffe&&i>1||pagine&&!$('reprise-pages').value&&i>0;
    options.push(option);
  }
  choix.replaceChildren(...options);
  choix.value=options.some(o=>o.value===precedent&&!o.disabled)?precedent:'-1';
}
function parametresTexte(c){
  const d=c.width;
  const profils=profilsEtages(c).map(({couches,experts:e,top_k,largeurs_experts,largeurs_partages})=>{
    const h=e&&largeurs_experts||3*d,q=largeurs_partages||2*d,wExpert=(2*d+1)*h+d;
    const partage=e&&c.partage?(2*d+1)*q+d:0;
    const tetes=d>=256&&d%64===0?d/64:4;
    const gain=2*(d+1)*(d/tetes)*(tetes-(c.attention_config?.kv_heads||tetes));
    const commun=4*d*d+8*d-gain+(e?(d+1)*e:0)+partage;
    return {couches,experts:e,top_k,h,q,wExpert,partage,poids:couches*(commun+wExpert*(e||1))+2*d,
      actifs:couches*(commun+wExpert*(e?Math.min(e,top_k):1))};
  });
  const portes=c.porte_contexte?Math.max(0,c.etages-1):0;
  return {profils,total:portes+c.vocab*d+profils.reduce((s,p)=>s+p.poids,0),
    actifs:portes+c.vocab*d+2*d+profils.reduce((s,p)=>s+p.actifs,0)};
}
const champsArchitecture = ['etages','width','partage','vocab','contexte'];
function memeArchitecture(a,b){
  return Boolean(b&&champsArchitecture.every(k=>a[k]===b[k])&&
    JSON.stringify(profilsEtages(a))===JSON.stringify(profilsEtages(b)));
}

function comparaisonPretrain(c, actifs){
  if(c.mode!=='nouveau' || c.vision || !presets.syncro160_pre || !presets.syncro420_pre)return null;
  const actifs420=parametresTexte(presets.syncro420_pre).actifs;
  if(memeArchitecture(c,presets.syncro160_pre))
    return {reference:actifs420/actifs,autre:actifs420/actifs,nom:'Syncro-420M-FR'};
  if(memeArchitecture(c,presets.syncro420_pre))
    return {reference:1,autre:parametresTexte(presets.syncro160_pre).actifs/actifs,nom:'Syncro-160M-FR'};
  return null;
}

function debitPrevisionnel(facteur=1){
  const saisie=Number($('reference').value);
  if(saisie>0)return {min:saisie,max:saisie,origine:'débit saisi'};
  const mesure=assistantGuide?.mesure(config());
  if(mesure?.debit)return {min:mesure.debit,max:mesure.debit,origine:'sonde synthétique · hors validation'};
  const vitesse=telemetrie?.run?.actif ? telemetrie.run.vitesse : null;
  if(vitesse>0)return {min:vitesse,max:vitesse,origine:'mesure du run suivi'};
  const origine=facteur===1?'scénarios de débit · non mesurés':'projection depuis le 420M · non mesurée';
  return {min:5000*facteur,max:10000*facteur,origine};
}

function dureePrevisionnelle(secondes){
  return secondes>=86400 ? n(secondes/86400)+' j' : temps(secondes);
}

function fourchette(min,max,formater){
  return min===max ? formater(min) : formater(min)+' à '+formater(max);
}

let espacesPages={};
function actualiserEspaces(){return chargerModeles();}
function afficherVolumes(){
  const volume=$('volume-pages'),avant=volume.value;
  htmlSiChange(volume,Object.keys(espacesPages).map(k=>'<option value="'+esc(k)+'">'+(k==='studio'?'Studio':'Dossier personnel')+'</option>').join(''));
  if(espacesPages[avant])volume.value=avant;
  remplirReprises();
}
function remplirReprises(){
  const espace=espacesPages[$('volume-pages').value];
  const el=$('reprise-pages'),avant=el.value;
  const reprise=espace?.reprises[avant];
  $('reprise-annuler').hidden=!avant;
  texteSiChange($('reprise-repere'),avant?avant+' · '+(reprise?'pas '+n(reprise.step):'checkpoint indisponible'):'Poids neufs · pour reprendre, choisis Reprise puis une base [INT4].');
  texteSiChange($('chemin-pages'),espace?espace.chemin+' · '+gio(espace.libre)+' libres':'Volume à vérifier');
  estimer();
}
$('relire-pages').onclick=()=>actualiserEspaces().catch(message);
function annulerPages(){
  if($('reprise-pages').value){
    $('reprise-pages').value='';$('base').value='';
    form.elements.mode.value='nouveau';appliquerBase();
  }
  remplirReprises();
}
$('reprise-annuler').onclick=annulerPages;
$('volume-pages').onchange=annulerPages;
$('reprise-pages').onchange=(ajouter=false)=>{
  const ajout=ajouter===true||(typeof ajouter==='object'&&form.elements.mode.value==='ajouter_etage');
  const choix=espacesPages[$('volume-pages').value]?.reprises[$('reprise-pages').value];
  for(const k of ['pas','batch'])delete form.elements[k].dataset.origine;
  if(!choix)return;
  preparerParcours(choix);
  const dernier=profilsEtages(choix.config).at(-1);
  for(const [k,v] of Object.entries({couches:dernier.couches,experts:dernier.experts,top_k:dernier.top_k,specialiste:dernier.largeurs_experts,partage:dernier.largeurs_partages}))$('aj-'+k).value=v;
  $('joint-int4').value='0';
  const idBase=espacesPages[$('volume-pages').value].chemin.replace(/\/$/,'')+'/'+$('reprise-pages').value;
  const source=choix.source||{},valeurs={...choix.config,collectif:choix.collectif,atelier_corpus:source.atelier_corpus,extension:false,geler_llm:false,mode:ajout?'ajouter_etage':'resume',base:idBase,reprise_pages:$('reprise-pages').value,offload:false,compile:false,vision:false,workers:'',etage_actif:-1,kernels:config().kernels};
  for(const k of ['train_file','val_file','hf_dataset','hf_config','hf_split','text_field','hf_rows','data'])
    if(typeof source[k]==='string')valeurs[k]=source[k]==='None'?'':source[k];
  if(valeurs.hf_dataset||valeurs.train_file)valeurs.data='';
  if(ajout)Object.assign(valeurs,{lr_plan:'auto',lr_chauffe:-1,lr_routeur:.5,lr_lion:1,lr_fin:.25,lr_patience:4,lr_reduction:.5,lr_auto:true,etage_actif:'ajout-int4',profondeur:1,efficacite:null});
  valeurs.streaming=source.streaming==='True';
  const recette=choix.recette;
  if(!ajout&&recette){
    const {device,workers,construction_int4,objectif,pas,...options}=recette;
    Object.assign(valeurs,options,{etage_actif:construction_int4?.actif??-1});
    if(objectif>choix.step)valeurs.pas=objectif-choix.step;
    if(construction_int4?.joint>0){
      $('joint-int4').value='manuel';
      $('pas-joint-int4').value=Math.min(construction_int4.joint,valeurs.pas||construction_int4.joint);
    }
  }
  regler(valeurs);
};
$('stockage').onchange=()=>{actualiserEtagesActifs();if($('stockage').value==='standard')annulerPages();else if($('stockage').value!=='standard')actualiserEspaces().catch(message);};
function correctionsPages(c){
  const erreurs=[],f=form.elements;
  if(c.couture){
    const motif=obstacleCouture(unifie.find(x=>x.id===$('base').value));
    if(motif)erreurs.push([motif,$('base')]);
  }
  if(c.profondeur!==1&&(c.workers.trim()||c.offload||c.vision||c.etage_actif!==-1||c.cycle_etages||c.construction_int4))
    erreurs.push(['Gradient partagé · choisis tous les étages simultanés en texte local, sans offload classique, ni croissance.', $('profondeur')]);
  if(c.stockage==='standard')return erreurs;
  if(f.mode.value==='ajouter_etage'&&!c.construction_int4?.ajout)return [['Resélectionne le checkpoint INT4 de départ.',$('base')]];
  if(c.construction_int4){
    const p=c.construction_int4;
    if(!contexteHote.construction_int4)erreurs.push(['Redémarre le serveur Studio pour activer la construction progressive INT4.',$('etage-actif')]);
    if(c.layers>128||c.etages>32)erreurs.push(['Réduis les couches ajoutées. Limite de 128 couches et 32 étages.',$('aj-couches')]);
    if(p.ajout&&p.ajout.top_k>p.ajout.experts)erreurs.push(['Le Top-K dépasse le nombre d’experts du nouvel étage.',$('aj-top_k')]);
    if(p.joint>Math.min(...(c.paliers?.map(x=>x.pas)||[c.pas])))erreurs.push(['Réduis la consolidation au nombre de pas du plus petit palier.',$('pas-joint-int4')]);
  }
  if(c.parcours_int4){
    const p=c.parcours_int4;
    if(!contexteHote.progression_int4)erreurs.push(['Redémarre le serveur Studio pour activer le parcours INT4.',$('long-actif')]);
    if(p.fenetres.some(x=>!Number.isInteger(x)||x<=0)||p.distantes.some(x=>!Number.isInteger(x)||x<0))
      erreurs.push(['Contexte long · indique une fenêtre positive et un nombre de pages positif ou nul par étage.',$('fenetres')]);
    if(p.lots.some(x=>x>espacesPages[c.volume_pages].reprises[c.reprise_pages].config.batch))
      erreurs.push(['Budget · réduis le batch au maximum de la base ou choisis Automatique.',$('long-auto')]);
  }else if(espacesPages[c.volume_pages]?.reprises[c.reprise_pages]?.progression)
    erreurs.push(['Ce checkpoint utilise la lecture segmentée. Active le parcours INT4.',$('long-actif')]);
  if(c.reprise_pages&&!espacesPages[c.volume_pages]?.reprises[c.reprise_pages])erreurs.push(['Checkpoint INT4 indisponible. Choisis une autre reprise dans le catalogue.', $('models')]);
  if('distant' in contexteHote&&contexteHote.objectifs_multiples&&!contexteHote.pages_profils)
    erreurs.push(['Le serveur Studio ouvert utilise une ancienne version. Garde tes dimensions et redémarre le serveur pour utiliser les profils personnalisés et la cadence de sauvegarde en RAM.']);
  if(c.mode!=='nouveau')erreurs.push(['Architecture · choisis Nouveau modèle. Pour continuer un modèle INT4, choisis ensuite un INT4 en haut et clique sur Reprendre.',f.mode]);
  if(c.workers.trim())erreurs.push(['Architecture · vide le champ Workers distants.',f.workers]);
  if(c.etage_actif!==-1||c.cycle_etages||c.cycle_sft_passages!=null)
    erreurs.push(['Architecture · sélectionne Tous les étages simultanés (standard). Le moteur paginé gère lui-même la rotation.',f.etage_actif]);
  for(const k of ['compile','offload','geler_llm','vision'])if(c[k])
    erreurs.push(['Performance · décoche « '+options[k][0]+' ».'+(k==='offload'?' Le stockage INT4 gère déjà les transferts.':''),f[k]]);
  if(c.experts_etages){
    profilsEtages(c).forEach((p,i)=>{
      if(p.experts<1||p.top_k>p.experts)erreurs.push(['Architecture · étage '+i+' · règle Experts sur au moins '+p.top_k+' pour conserver ce Top-K.',$('editeur-etages').children[i]?.querySelector('[data-profil=experts_etages]')]);
    });
  }else if(c.experts<1||c.top_k>c.experts)erreurs.push(['Architecture · règle Experts MoE sur au moins '+c.top_k+' pour conserver ce Top-K.',f.experts]);
  return erreurs;
}
function afficherCorrectionsPages(c){
  const bloc=$('corrections-pages'),liste=correctionsPages(c);
  bloc.hidden=!liste.length;
  if(!liste.length)return;
  htmlSiChange(bloc,'<b>Avant de lancer</b>'+liste.map(([texte,champ],i)=>
    '<p>'+esc(texte)+(champ?' <button class="subtle" type="button" data-correction="'+i+'">Voir le réglage</button>':'')+'</p>').join(''));
  bloc.onclick=e=>{
    const champ=liste[e.target.dataset.correction]?.[1];
    if(!champ)return;
    allerEtape(Number(champ.closest('[data-etape]').dataset.etape),false);
    for(let d=champ.closest('details');d;d=d.parentElement.closest('details'))d.open=true;
    champ.scrollIntoView({block:'center'});
    champ.focus({preventScroll:true});
  };
}
function jauges(c,m,gpu,disque,besoin){
  const ram=telemetrie?.ressources?.ram?.libre;
  const ligne=(nom,v,libre)=>{
    const pct=libre?Math.min(100,100*v/libre):0;
    return '<div class="ligne-jauge"><span>'+nom+'</span><b>'+gio(v)+' / '+gio(libre)+'</b></div><div class="meter"><div class="'+(pct>85?'limite':'')+'" style="width:'+pct+'%"></div></div>';
  };
  const pagine=c.stockage!=='standard';
  $('cadence-ram').hidden=form.elements.sauvegarde_minutes.disabled=c.stockage!=='ram';
  $('cadence-disque').hidden=c.stockage!=='disque';
  const pic=pagine&&espacesPages[c.volume_pages]?.reprises[c.reprise_pages]?.pic;
  const cible=cibleAux(c.device),aux=telemetrie?.ressources?.gpu?.find(g=>'cuda:'+g.index===cible);
  const cartes=telemetrie?.ressources?.gpu;
  if(cartes){
    const t=trMateriel;
    texteSiChange($('gpu-role'),descriptionMachine(c.device,cartes,aux,t));
    texteSiChange($('aux-plan'),(gpu?gpu.nom:'CPU')+t(' · tests sur ',' · checks on ')+(aux?aux.nom+' · '+tailleLibre(aux):'CPU')+
      (c.workers?.length?t(' · Les machines distantes ont leur propre mémoire.',' · Remote workers use separate memory.'):''));
  }
  htmlSiChange($('jauges'),(gpu?ligne(pagine?'VRAM · budget à 90 %':'VRAM',m.vram,gpu.libre*(pagine ? .90 : 1)):'')+
    ligne(c.device==='cpu'?'RAM · CPU':pagine?'RAM estimée':'RAM · relais et poids déchargés',ramProjet(c,m),ram)+ligne('Disque',besoin,disque)+
    '<p class="hint">Prévision / espace libre · hors corpus et système.'+(pic?' Pic GPU mesuré au checkpoint sélectionné · '+gio(pic):'')+'</p>');
  $('reglages-pages').hidden=$('kernel-pages').hidden=$('faisabilite-pages').hidden=!pagine;
  for(const k of ['experts','pages'])document.querySelector('[data-kernel="'+k+'"]').disabled=pagine;
  form.elements.moteur.closest('details').hidden=pagine;
  $('impact-controleur').closest('.pli').hidden=false;
  if(pagine)$('hors-cycle').hidden=true;
  $('choix-precision').hidden=!pagine;
  $('precision-experts').disabled=!!c.reprise_pages;
  if(pagine){
    $('precision-experts').value=c.precision_experts||'int4';
    const bf=c.precision_experts==='bf16';
    form.elements.ouverture_fusionnee.closest('label').hidden=bf;
    form.elements.ouverture_fusionnee.closest('label').nextElementSibling.hidden=bf;
    texteSiChange($('budget-experts'),trMateriel('Copies BF16 gelées · au plus ','Frozen BF16 copies · up to ')+gio(m.copiesBF||0)+trMateriel(' dans le cache. Temporaires groupés prévus · ',' inside the cache. Estimated grouped workspace · ')+gio(m.espaceGroupe||0));
    texteSiChange($('precision-impact'),(bf?'BF16':'INT4')+' · '+trMateriel('Poids du checkpoint ','Checkpoint weights ')+gio(m.poidsCheckpoint)+' · '+trMateriel('Optimiseur ','Optimizer ')+gio(m.optimiseurCheckpoint));
  }
  if(pagine)htmlSiChange($('schema-pages'),'<span>'+gio(besoin)+' disque</span><i>→</i><span>'+gio(m.residentCpu+m.relaisRam)+' RAM</span><i>→</i><span class="actuel">'+n(c.tranche)+' experts / tranche</span>');
}
function configurerConstruction(c){
  if(c.stockage==='standard')return;
  const ajout=form.elements.mode.value==='ajouter_etage'&&!!c.reprise_pages;
  if(!ajout&&!(c.etage_actif>=0))return;
  const base=espacesPages[c.volume_pages]?.reprises[c.reprise_pages]?.config;
  if(ajout&&!base)return;
  const actif=ajout?base.etages:c.etage_actif;
  const joint=actif>0?($('joint-int4').value==='manuel'?+$('pas-joint-int4').value:+$('joint-int4').value):0;
  c.construction_int4={actif,joint};
  c.etage_actif=-1;
  if(!base)return;
  const batch=c.batch,a=c.attention_config;
  Object.assign(c,base,{batch,attention_config:$('long-actif').checked?a:base.attention_config||{}});
  if(!ajout)return;
  const p=profilsEtages(base),v={};
  for(const k of ['couches','experts','top_k','specialiste','partage'])v[k]=+$('aj-'+k).value;
  c.construction_int4.ajout=v;
  c.layers+=v.couches;c.etages++;
  c.experts=Math.max(c.experts,v.experts);
  for(const [cle,champ,nouveau] of [['couches_etages','couches','couches'],['experts_etages','experts','experts'],
    ['top_k_etages','top_k','top_k'],['largeurs_experts','largeurs_experts','specialiste'],['largeurs_partages','largeurs_partages','partage']])
    c[cle]=[...p.map(x=>x[champ]),v[nouveau]];
}
$('creer-e0').onclick=()=>{
  const c=config(),p=profilsEtages(c)[0];
  if(c.etages>1){
    form.elements.layers.value=p.couches;form.elements.experts.value=p.experts;form.elements.top_k.value=p.top_k;
    for(const k of dimensionsMoE)$(k).value=p[k];
  }
  form.elements.etages.value=1;
  $('profil-etages').value='uniforme';afficherEditeurEtages(null);
  actualiserEtagesActifs();$('etage-actif').value='0';estimer();
};
$('ajouter-int4').onclick=()=>{
  if(!$('reprise-pages').value)return;
  form.elements.mode.value='ajouter_etage';
  $('profondeur').value='1';
  efficacite.restaurer(null);
  appliquerBase();estimer();
};
function intervalleCroissance(etages){
  return +$('croissance-intervalle').value||(etages===1?250:10);
}
function avisCroissance(m){
  const taille=intervalleCroissance(m.etages), patience=+$('croissance-patience').value;
  const marge=+$('croissance-marge').value, limite=+$('croissance-limite').value;
  const points=m.series[taille].slice(-patience-1);
  const gains=points.slice(1).map((p,i)=>100*(points[i].perte-p.perte)/Math.max(1e-12,points[i].perte));
  const recent=m.dernier, faibles=100*recent.faibles/m.experts;
  let avis;
  if(gains.length<patience)avis='Continuer à mesurer · '+gains.length+' / '+patience+' intervalles disponibles.';
  else if(gains.at(-1)<-marge||recent.perte>points.at(-1).perte*(1+marge/100))
    avis='Perte en hausse · vérifier les données et le taux d’apprentissage avant tout ajout.';
  else if(gains.at(-1)>marge||recent.perte<points.at(-1).perte*(1-marge/100))
    avis='La prédiction progresse encore · continuer à cette taille.';
  else if(!gains.every(g=>Math.abs(g)<=marge))avis='Évolution encore irrégulière · attendre un plateau confirmé.';
  else if(m.routes<20*m.experts)avis='Trop peu de sélections pour juger le routage · élargir le lot témoin avant de conclure.';
  else if(faibles>limite)avis='Plateau et routage déséquilibré · examiner les experts et le corpus avant d’agrandir.';
  else if(m.etages>=7)avis='Plateau au palier 7 · comparer les checkpoints avant de prolonger le parcours.';
  else avis='Plateau possible · tester E'+m.etages+' si les récits stagnent aussi. Comparer à une poursuite à taille égale sur le même budget.';
  return {avis,points,gains,taille};
}
function afficherCroissance(m){
  $('croissance-direct').hidden=!m;
  if(!m)return;
  const {avis,points,gains,taille}=avisCroissance(m), d=m.dernier;
  const ligne=points.map((p,i)=>'<span title="'+n(p.tokens)+' tokens">'+p.perte.toFixed(4)+(i?' ('+n(gains[i-1])+' %)':'')+'</span>').join(' → ');
  htmlSiChange($('croissance-bilan'),'<strong>'+esc(avis)+'</strong><p>Dernier témoin · E'+(m.etages-1)+' · pas '+n(d.pas)+' · '+n(d.tokens)+' tokens lus · perte '+d.perte.toFixed(4)+' · '+d.faibles+' / '+m.experts+' experts peu sollicités sur '+n(m.routes)+' sélections.</p><p>Jalons de '+taille+' M · perte et gain relatif (positif si la perte baisse)</p>'+ligne);
}
for(const el of $('croissance-direct').querySelectorAll('select')){
  const cle='syncro.'+el.id;
  const choix=localStorage.getItem(cle);
  if([...el.options].some(o=>o.value===choix))el.value=choix;
  el.onchange=()=>{localStorage.setItem(cle,el.value);afficherCourbes(telemetrie?.run);estimer();};
}

function compatible3060(c){
  const p=presets?.moe_3060_7b;
  return !!(p&&c&&c.etages>=1&&c.etages<=7&&c.stockage!=='standard'&&
    Number.isInteger(c.vocab)&&c.vocab>=128&&c.vocab<=262144&&['width','contexte','partage','tranche'].every(k=>c[k]===p[k])&&
    profilsEtages(c).every(e=>e.couches===p.layers&&e.experts===p.experts&&e.top_k===p.top_k&&
      dimensionsMoE.every(k=>e[k]===p[k][0])));
}
function preparerPhase3060(ajout){
  const base=espacesPages[$('volume-pages').value]?.reprises[$('reprise-pages').value]?.config;
  if(!compatible3060(base)||$('long-actif').checked||(ajout&&base.etages>=7))return;
  const p=presets.moe_3060_7b;
  if(ajout){
    const dernier=profilsEtages(base).at(-1);
    for(const [cle,val] of Object.entries({couches:dernier.couches,experts:dernier.experts,top_k:dernier.top_k,
      specialiste:dernier.largeurs_experts,partage:dernier.largeurs_partages}))$('aj-'+cle).value=val;
    $('joint-int4').value='-1';
  }
  $('profondeur').value=ajout?'1':'-1';
  $('placement-global').value='auto';
  // L’ajout gère déjà le gel. Garder le flux et le curseur du checkpoint.
  efficacite.restaurer(!ajout&&base.etages>=2?{ciblage:'auto',patience:3,gain:.005}:null);
  reglerKernels(p.kernels);
  form.elements.mode.value=ajout?'ajouter_etage':'resume';
  regler({stockage:p.stockage,etage_actif:ajout?'ajout-int4':-1,checkpointing:true,
    cache_mio:p.cache_mio,anticiper:true,prefetch:true,refresh:p.refresh,report:p.report,
    sauvegarde_minutes:p.sauvegarde_minutes,lr_auto:true,batch:p.batch,pas:Math.ceil((ajout?100e6:10e6)/(p.batch*p.contexte)),
    auxiliaire:0,rotation:false,collectif:null,controleur_auto:false});
}
$('suite-3060').onclick=()=>preparerPhase3060(true);
$('global-3060').onclick=()=>preparerPhase3060(false);
function afficherParcours3060(c){
  const base=espacesPages[c.volume_pages]?.reprises[c.reprise_pages]?.config;
  const visible=!c.parcours_int4&&compatible3060(c)&&(!c.reprise_pages||compatible3060(base));
  $('parcours-3060').hidden=!visible;
  if(!visible)return;
  const p=presets.moe_3060_7b;
  const mesures=espacesPages[c.volume_pages]?.reprises[c.reprise_pages]?.croissance;
  texteSiChange($('avis-3060'),base?(mesures?avisCroissance(mesures).avis:'Aucun relevé comparable sur cette sauvegarde. Consulte la télémétrie avant de décider.'):'Le premier budget couvre E0 seul. Chaque ajout propose ensuite 100 M de tokens et chaque passe globale 10 M.');
  const ligne=Array.from({length:7},(_,i)=>{
    const total=parametresTexte({...p,vocab:c.vocab,etages:i+1,layers:p.layers*(i+1)}).total;
    const texte='E'+i+' · '+n(total/1e9)+' B';
    return i+1===c.etages?'<b>'+texte+'</b>':texte;
  });
  htmlSiChange($('paliers-3060'),ligne.join(' → '));
  $('suite-3060').hidden=!base||base.etages>=7||!!c.construction_int4?.ajout;
  $('global-3060').hidden=!base||base.etages<2||!!c.construction_int4?.ajout;
  if(base)texteSiChange($('suite-3060'),'Préparer E'+base.etages+' · +100 M tokens');
  texteSiChange($('conseil-3060'),!base?'Seul E0 sera créé. Sélectionne ensuite sa sauvegarde INT4 en Reprise.':
    c.construction_int4?.ajout?'Après cet ajout, reprends le nouveau checkpoint pour corriger tous les étages ensemble.':
    base.etages===1?'Prépare E1 après validation de E0. Le bouton règle la consolidation automatique et le recalcul des activations pour garder une marge en VRAM.':
    'Le bouton de passe globale prépare environ 10 M de tokens. Après 3 variations consécutives de la perte d’un étage dans une marge de 0,5 %, le ciblage peut le geler, en commençant par E0. Une hausse de la perte finale supérieure à 0,5 % réactive tous les étages. Réglable dans Budget.');
}
function afficherConstruction(c,estimations,gpu,profils){
  const pagine=c.stockage!=='standard',plan=c.construction_int4,ajout=plan?.ajout;
  $('construction-pages').hidden=!pagine;
  if(ajout&&$('ajout-plan').hidden){
    $('preset-fiche').hidden=true;
    $('preset-etat').hidden=true;
    choixPreset.value='';
    presetActif=null;
  }
  $('ajout-plan').hidden=!ajout;
  if(ajout){
    const en=document.documentElement.lang==='en';
    const etages=Array.from({length:plan.actif},(_,i)=>'E'+i).join(' · ');
    texteSiChange($('ajout-base'),c.reprise_pages+' · '+(c.layers-ajout.couches)+(en?' layers':' couches'));
    texteSiChange($('ajout-cible'),etages+' → E'+plan.actif+'  ·  '+plan.actif+' → '+c.etages+(en?' stages':' étages'));
    texteSiChange($('ajout-phase'),(en?'Only E':'Seul E')+plan.actif+(en?' trains initially. ':' apprend au départ. ')+
      (!plan.joint?(en?'Earlier stages stay frozen.':'Les étages précédents restent gelés.'):
      (en?'Final consolidation with E':'Consolidation finale avec E')+(plan.actif-1)+(plan.joint<0?(en?' if memory allows.':' si la mémoire le permet.'):' · '+plan.joint+(en?' steps':' pas'))));
  }
  afficherParcours3060(c);
  $('nouvel-int4').hidden=$('nouvel-int4').disabled=!ajout;
  $('coordination-int4').hidden=!(plan?.actif>0);
  $('manuel-int4').hidden=$('pas-joint-int4').disabled=!(plan?.actif>0&&$('joint-int4').value==='manuel');
  $('pas-joint-int4').max=Math.min(...(c.paliers?.map(x=>x.pas)||[c.pas]));
  if(!pagine)return;
  $('creer-e0').hidden=!!c.reprise_pages||c.etages===1;
  $('ajouter-int4').hidden=!c.reprise_pages||!!ajout||c.etages>=32||c.layers>=128;
  $('aj-partage').closest('label').hidden=!c.partage;
  texteSiChange($('construction-explication'),!c.reprise_pages?
    (c.etages===1?'E0 sera autonome. Après sa sauvegarde, choisis Ajouter un étage puis sélectionne E0 comme base.':'Pour créer une base autonome, commence avec un seul étage. Le bouton conserve le profil de E0.'):
    ajout?'E'+plan.actif+' apprend à partir des sorties de la base. Le nouveau modèle aura '+n(c.layers)+' couches. Pour conserver le nombre d’étages actuel, choisis Reprise dans Stratégie.':
    'Pour agrandir la base, choisis Ajouter un étage dans Stratégie. Pour entraîner un étage existant, utilise le mode d’exécution. Les autres modèles du catalogue restent disponibles.');
  htmlSiChange($('schema-construction'),profils.map((p,i)=>'<div class="aide-pas"><b>E'+i+' · '+(!plan||i===plan.actif?'apprend':plan.joint&&i===plan.actif-1?'gelé puis conjoint':'gelé')+'</b><br>'+n(p.couches)+' couches · '+n(p.experts)+' experts<br>'+n(p.poids)+' paramètres</div>').join(''));
  const joint=plan?.joint;
  const pic=Math.max(...estimations.map(x=>x.paire||0));
  const conseil=$('batch-paire');
  conseil.hidden=true;
  if(joint&&gpu&&pic>gpu.libre*.85&&!c.paliers){
    for(let b=Math.floor(c.batch/2);b>0;b=Math.floor(b/2)){
      const essai=memoirePages({...c,batch:b},profils);
      if(essai.paire<=gpu.libre*.85&&essai.vram<=gpu.libre*.90){
        conseil.hidden=false;
        texteSiChange(conseil,'Passer au batch '+n(b)+' · paire estimée à '+gio(essai.paire));
        conseil.onclick=()=>{form.elements.batch.value=b;estimer();};
        break;
      }
    }
  }
  const cout=joint?' Pic estimé pour la paire '+gio(pic)+'. '+(gpu&&pic>gpu.libre*.85?
    (joint===-1?'Marge insuffisante sur au moins un palier. La paire y sera ignorée.':'Réduis le batch ou désactive la consolidation avant de lancer.'):''):'';
  const pas=c.paliers?.map(x=>x.pas)||[c.pas];
  const duree=joint===-1?pas.reduce((s,v)=>s+pasConsolidation(v),0):joint*pas.length;
  texteSiChange($('impact-int4'),plan?
    (c.reprise_pages?'Nouveau dossier · base préservée. ':'')+
    (plan.actif===0?'E0 et le vocabulaire apprennent. '+(c.etages>1&&!c.reprise_pages?'Les étages supérieurs restent aléatoires. ':''):'Vocabulaire gelé. ')+
    (joint?n(duree)+' pas conjoints prévus sur '+n(c.pas)+' avec E'+(plan.actif-1)+'.'+cout:'Aucun pas conjoint.'):
    'Chaque étage apprend avec sa propre perte, l’un après l’autre sur le même paquet.'+(c.reprise_pages&&!c.paliers?' Reprise dans le dossier sélectionné.':''));
}

function memoireLongue(c,profils){
  const a=c.attention_config,d=c.width,b=c.batch,t=c.contexte,h=d>=256&&d%64===0?d/64:4;
  const kv=a.kv_heads||h,p=a.page,u=d/h,s=Math.min(t,c.parcours_int4.segment);
  let gpu=0,ram=0,travail=0;
  profils.forEach(({couches:l},i)=>{
    const f=a.fenetres[i]??a.fenetres.at(-1),r=a.distantes[i]??a.distantes.at(-1);
    const local=Math.min(t,f+2*p),span=Math.min(t,local+r*p);
    gpu+=l*b*local*kv*u*8;
    if(r){ram+=l*b*t*kv*(a.bits===0?8*u:a.bits===8?2*u+8:u+8);gpu+=l*b*Math.ceil(t/p)*u*8;}
    travail=Math.max(travail,b*l*(8*kv*u*span*Math.ceil(s/p)+4*h*s*span));
  });
  if(c.parcours_int4.deport)ram+=travail+b*s*d*32*Math.max(...profils.map(p=>p.couches));
  return {gpu:gpu+travail,ram};
}
function preparerParcours(m){
  $('long-kv').value=String(m.progression?.bits_kv??(m.config.precision_experts==='bf16'?0:4));
  const cible=$('long-cible'), debut=m.config.contexte;
  cible.replaceChildren(new Option('Retravailler '+n(debut),debut));
  let t=debut;
  while(t<1048576){
    t=Math.min(t*2,1048576);
    cible.add(new Option(n(t)+' tokens'+(t===1048576?' · 1 M':''),t));
  }
  cible.selectedIndex=m.progression?.position<m.progression?.palier?0:Math.min(1,cible.length-1);
  $('long-actif').checked=!!m.progression;
  $('long-segment').value=String(m.progression?.segment||512);
}
function planifierLong(c){
  const m=c.stockage!=='standard'&&espacesPages[c.volume_pages]?.reprises[c.reprise_pages];
  if(!m||!$('long-actif').checked)return;
  const base=m.config,initial=base.attention_config||{},a=c.attention_config;
  if(c.profondeur===-1)c.profondeur=c.construction_int4?1:0;
  const cible=Math.max(base.contexte,+$('long-cible').value),segment=+$('long-segment').value;
  const tours=Math.max(1,Math.min(10000,+$('long-tours').value||1));
  const opt=c.parcours_int4={cible,segment,tours,bits_kv:+$('long-kv').value,auto:$('long-auto').value==='auto',deport:$('long-deport').checked,
    exposant:+$('long-rope').value,sonde:$('long-sonde').checked,seuil:$('long-sonde').checked&&$('long-seuil').checked,
    fenetres:a.fenetres?.length?a.fenetres:Array.from({length:base.etages},(_,i)=>Math.min(4096,1024*2**i)),
    distantes:a.distantes?.length?a.distantes:[0],page:a.page||256,lots:[]};
  const batch=c.batch;
  Object.assign(c,c.construction_int4?{}:base,{extension:false,contexte:cible,attention_config:{...initial,fenetres:opt.fenetres,
    distantes:opt.distantes,page:opt.page,cpu:true,bits:opt.bits_kv}});
  const gpu=c.device==='cpu'?null:telemetrie?.ressources?.gpu?.find(g=>g.index===Number(c.device.split(':')[1]||0));
  const ram=telemetrie?.ressources?.ram?.libre,profils=parametresTexte(c).profils;
  const lignes=[];
  let t=base.contexte;
  do{
    t=Math.min(cible,t*2);
    const facteur=(initial.facteur||1)*(t/base.contexte)**opt.exposant;
    const pas=Math.ceil(t/segment);
    let b=opt.auto?Math.max(1,Math.min(8,base.batch,Math.floor(base.batch*base.contexte/t))):batch;
    let mem,ok;
    do{
      mem=memoirePages({...c,contexte:t,batch:b,refresh:Math.min(c.refresh,pas),pas},profils);
      ok=(!gpu||(mem.vram<=gpu.libre*.90&&(!mem.paire||mem.paire<=gpu.libre*.85||c.construction_int4.joint===-1&&b===1)))&&(!ram||mem.residentCpu+mem.relaisRam<=ram*.82);
      if(ok||b<=1||!opt.auto)break;
      b=Math.floor(b/2);
    }while(true);
    opt.lots.push(b);
    lignes.push({t,b,facteur,pas:pas*tours,mem,ok,paquets:Math.ceil(pas/Math.max(1,c.refresh))*tours});
  }while(t<cible);
  c.pas=lignes.reduce((s,x)=>s+x.pas,0);
  c.batch=lignes.at(-1).b;
  c.attention_config.facteur=lignes.at(-1).facteur;
  Object.defineProperty(c,'paliers',{value:lignes});
}
function afficherLong(c){
  const m=c.stockage!=='standard'&&espacesPages[c.volume_pages]?.reprises[c.reprise_pages];
  $('extension-pages').hidden=!m;
  const p=c.parcours_int4;
  $('long-options').hidden=!p;
  $('long-seuil').disabled=!$('long-sonde').checked;
  $('long-tours').disabled=!p;
  for(const id of ['facteur','bases','bits','cpu'])$(id).closest('label').hidden=!!p;
  form.elements.extension.closest('label').hidden=!!m;
  if(!m)return;
  const dernier=m.progression?.mesures?.at(-1);
  texteSiChange($('long-base'),'Base · '+n(m.config.contexte)+' tokens'+(m.progression?' · dernier parcours '+n(m.progression.position)+' / '+n(m.progression.palier):'')+
    (dernier?' · rappel à '+n(dernier.palier)+' tokens · '+(dernier.etat||dernier.succes+'/2'):''));
  if(!p)return;
  const lignes=c.paliers,libre=telemetrie?.ressources?.gpu?.some(g=>g.index===Number(c.device.split(':')[1]||0));
  texteSiChange($('long-schema'),n(p.cible)+' tokens → '+n(Math.ceil(p.cible/p.segment))+' segments par séquence → '+n(c.pas)+' pas au total. '+Array.from({length:c.etages},(_,i)=>
    'E'+i+' · '+n(p.fenetres[i]??p.fenetres.at(-1))+' récents + '+n(p.distantes[i]??p.distantes.at(-1))+' × '+n(p.page)+' distants').join(' / '));
  htmlSiChange($('long-plan'),'<div class="kernel-scroll"><table><thead><tr><th>Contexte</th><th>RoPE</th><th>Batch</th><th>Pas</th><th>VRAM</th><th>RAM</th></tr></thead><tbody>'+
    lignes.map(x=>'<tr><td>'+n(x.t)+'</td><td>×'+n(x.facteur)+'</td><td>'+n(x.b)+'</td><td>'+n(x.pas)+'</td><td>'+gio(x.mem.vram)+'</td><td>'+gio(x.mem.relaisRam+x.mem.residentCpu)+(x.ok?'':' ⚠')+'</td></tr>').join('')+
    '</tbody></table></div><p>Estimations par palier, hors sonde et corpus. '+(!libre?'VRAM libre inconnue. ':'')+
    (lignes.some(x=>!x.ok)?'⚠ Budget dépassé. Réduis le segment, les fenêtres ou le batch. ':'')+
    'Le moteur vérifie la mémoire avant chaque palier. En automatique, il peut encore réduire le batch.</p>');
}
function ajouterJury(c,m){
  if(!c.collectif?.continu)return m;
  const cout=jury.reserve(c),taille=3*c.width*c.collectif.dimension+109;
  if(c.device==='cpu')m.residentCpu+=cout;
  else{
    m.vram+=cout;
    if(m.paire)m.paire+=2*cout;
    m.vramEtages=m.vramEtages.map(x=>x+cout);
  }
  m.poidsCheckpoint+=4*taille;m.optimiseurCheckpoint+=8*taille;
  return m;
}
function groupesGradient(c,n,rotation=0){
  const d=Math.min(n,c.profondeur??1)||n,groupes=[];
  if(!n)return groupes;
  const debut=c.rotation&&d<n?rotation%d:0;
  if(debut)groupes.push(Array.from({length:debut},(_,i)=>i));
  for(let i=debut;i<n;i+=d)groupes.push(Array.from({length:Math.min(d,n-i)},(_,k)=>i+k));
  return groupes;
}
const dessinerGradient=groupes=>groupes.map(g=>'<b style="display:inline-block;padding:6px 10px;margin:3px;background:#193941;color:#77ead7;border-radius:6px">'+g.map(i=>'E'+Number(i)).join(' ← ')+'</b>').join(' ');
function picsGradient(c,etages,commun){
  if(c.profondeur===1||!etages.length)return;
  const base=etages.map(m=>m.vram);
  for(let r=0;r<(c.rotation?etages.length:1);r++)for(const g of groupesGradient(c,etages.length,r)){
    const pic=g.reduce((s,j)=>s+base[j]-commun,commun);
    for(const i of g)if(pic>etages[i].vram){
      etages[i].etage+=pic-etages[i].vram;
      etages[i].vram=pic;
    }
  }
}
function globalInt4(c){
  return c.stockage!=='standard'&&c.etages>1&&(c.profondeur===0||c.profondeur>=c.etages)&&!c.construction_int4;
}
function repereMachine(gpu,ram,disque){
  if(![gpu?.libre,ram,disque].every(Number.isFinite))
    return 'Capacité MoE INT4 indisponible · mesures GPU, RAM et disque nécessaires';
  // Architecture fixe, indépendante des profils et du formulaire. À profondeur
  // donnée les coûts augmentent avec le nombre d’experts, placement imposé.
  const reference={device:'cuda:'+gpu.index,width:1024,vocab:32768,contexte:1024,batch:1,
    top_k:2,partage:true,largeurs_experts:[1472],largeurs_partages:[1024],
    stockage:'disque',tranche:4,cache_mio:512,checkpointing:true,anticiper:true,
    refresh:10,pas:100,profondeur:0,placement_global:'pagine'};
  const maxEtages=Math.min(champs.etages[3],Math.floor(champs.layers[3]/4));
  let meilleur=null,blocage='';
  for(let etages=1;etages<=maxEtages;etages++){
    let bas=reference.top_k,haut=champs.experts[3],limite='';
    while(bas<=haut){
      const experts=Math.floor((bas+haut)/2);
      const c={...reference,experts,etages,layers:4*etages};
      const {total,profils}=parametresTexte(c);
      const m=memoirePages(c,profils);
      const espace=2*(m.poidsCheckpoint+m.optimiseurCheckpoint)+(m.placement?.maxBloc??0);
      const travail=m.residentCpu+m.relaisRam;
      const manque=[m.vram>gpu.libre*.9&&'VRAM',travail>ram*.8&&'RAM',
        espace>disque*.9&&'disque'].filter(Boolean).join(', ');
      if(manque){
        limite=manque;
        haut=experts-1;
      }else{
        if(!meilleur||total>meilleur.params)
          meilleur={params:total,etages,experts,espace,travail,vram:m.vram};
        bas=experts+1;
      }
    }
    if(etages===1)blocage=limite;
    if(meilleur?.etages===etages)meilleur.limite=limite;
  }
  if(!meilleur)return 'MoE INT4 · aucune taille de référence ne tient actuellement · '+blocage;
  const m=meilleur;
  return gpu.nom+' · capacité estimée en MoE INT4 · '+tailleModele(m)+' de paramètres · '+
    m.etages+' × 4 couches · '+m.experts+' experts par couche · VRAM '+gio(m.vram)+
    ' · RAM '+gio(m.travail)+' · disque '+gio(m.espace)+
    (m.limite?' · limite à cette profondeur : '+m.limite:' · plafond d’experts du Studio atteint');
}
function memoirePages(c,profils){
  const longue=c.parcours_int4?memoireLongue(c,profils):{gpu:0,ram:0};
  const d=c.width,table=c.vocab*d,tokens=c.batch*Math.min(c.contexte,c.parcours_int4?.segment??c.contexte);
  let relaisRam=Math.min(c.refresh,c.pas)*tokens*d*12;
  const logitsTranche=16*Math.min(1024,tokens)*c.vocab;
  let fichier=table*12+2**24,poidsCheckpoint=table*4,maxBloc=0;
  const etages=profils.map((p,i)=>{
    const l=p.couches,e=p.experts??c.experts,h=p.h||c.largeurs_experts?.[0]||3*d,q=p.q||c.largeurs_partages?.[0]||2*d;
    const lignes=Math.ceil(((2*d+1)*h+d)/128),bf=c.precision_experts==='bf16';
    const un=lignes*(bf?512:136);
    const stable=4*d*d+20*d+e*(d+1)+(c.partage?(2*d+1)*q+d:0);
    const bloc=l*(un*e+12*stable);
    fichier+=bloc;maxBloc=Math.max(maxBloc,bloc);
    poidsCheckpoint+=l*(un*e/2+4*stable);
    const poids=4*(table+stable*l)+c.cache_mio*2**20,optimiseur=8*(table+stable*l);
    const routes=tokens*((24*(p.top_k??c.top_k)+16*e)*(c.checkpointing?1:l)+(c.checkpointing?4*d*(l-1):0));
    const travailGroupe=['auto','groupe'].includes(c.mode_experts)?24*Math.min(2**24,tokens*Math.min(e,c.tranche)*Math.max(d,h)):0;
    const temporaires=32*Math.min(2**22,tokens*Math.min(e,c.tranche)*Math.max(d,h))+travailGroupe;
    const etage=longue.gpu+6*(table+stable*l)+lignes*Math.min(c.tranche,e)*(bf?6144:4896)+logitsTranche+tokens*(72*d+8*h)*(c.checkpointing?1:l)+routes+temporaires;
    return {i,poids,optimiseur,etage,vram:poids+optimiseur+etage,travailGroupe,compact:l*e*un,ouvert:l*e*lignes*256};
  });
  const plan=c.construction_int4;
  const paire=plan?.joint?etages[plan.actif-1].vram+etages[plan.actif].vram-18*table-c.cache_mio*2**20:0;
  const libre=c.device==='cpu'?null:telemetrie?.ressources?.gpu?.find(g=>g.index===Number(c.device.split(':')[1]||0))?.libre;
  const joint=paire>0&&(plan.joint!==-1||!libre||paire<=libre*.85);
  if(plan)for(const m of etages)if(m.i!==plan.actif){
    const economie=m.optimiseur-8*table;
    m.optimiseur-=economie;m.vram-=economie;
  }
  const commun=18*table+c.cache_mio*2**20+longue.gpu;
  let profondeur=Math.min(c.profondeur??1,etages.length)||etages.length;
  const travail=n=>longue.ram+maxBloc*((c.anticiper?3:2)+Number(joint)+n-1)+table*12;
  let placement=null;
  if(globalInt4(c)&&etages.length>1){
    const o=c.efficacite;
    const scores=o?.professeur?16*c.vocab*Math.min(o.positions,tokens/o.machines):0;
    const juryGpu=scores+(c.collectif?.continu&&c.device!=='cpu'?jury.reserve(c):0);
    const resident=etages.reduce((s,p)=>s+p.vram-commun,commun)+juryGpu;
    const pagine=Math.max(...etages.map(p=>p.vram))+24*tokens*d+juryGpu;
    const ram=telemetrie?.ressources?.ram?.libre;
    const raison=c.parcours_int4?trMateriel('Lecture segmentée','Segmented reading'):libre!=null&&resident>libre*.90?'VRAM insuffisante en résident':
      ram!=null&&travail(profondeur)+relaisRam>ram*.82?'RAM de travail insuffisante en résident':null;
    const auto=!c.placement_global||c.placement_global==='auto';
    const mode=auto?(raison?'pagine':'resident'):c.placement_global;
    placement={mode,resident,pagine,maxBloc,octetsEtages:fichier-table*12-2**24,raison:auto?(raison||(libre==null&&c.device!=='cpu'?'VRAM à vérifier au lancement':'budget résident suffisant')):'choix manuel'};
    if(mode==='pagine'){
      profondeur=1;
      relaisRam=4*tokens*d*etages.length;
      for(const p of etages){p.vram+=24*tokens*d;p.etage+=24*tokens*d;}
    }
  }
  if(placement?.mode!=='pagine')picsGradient(c,etages,commun);
  const pic=etages.reduce((a,b)=>a.vram>b.vram?a:b);
  let plafondCache=c.cache_mio*2**20;
  if(c.cache_adaptatif&&libre&&!joint){
    const reduction=Math.min(c.cache_mio,Math.max(0,Math.ceil((pic.vram-libre*.90)/2**20)))*2**20;
    plafondCache-=reduction;
    for(const p of etages){p.vram-=reduction;p.poids-=reduction;}
  }
  const residentCpu=travail(profondeur)+(c.stockage==='ram'?fichier:0);
  const actif=plan?.actif??c.etage_actif;
  const place=plafondCache-etages.reduce((s,p)=>s+p.compact,0);
  const copiesBF=c.precision_experts==='bf16'||!(actif>=0)||!c.mode_experts||c.mode_experts==='standard'||c.device==='cpu'?0:
    Math.min(Math.max(0,place),etages.reduce((s,p)=>s+(p.i<actif?p.ouvert:0),0));
  return ajouterJury(c,{...pic,copiesBF,espaceGroupe:Math.max(...etages.map(p=>p.travailGroupe)),placement,paire,vram:joint?Math.max(pic.vram,paire):pic.vram,logitsTranche,relaisRam,residentCpu,poidsCheckpoint,optimiseurCheckpoint:fichier-poidsCheckpoint,
    surcoutAttention:c.parcours_int4?0:4*c.batch*c.contexte**2*Math.max(4,d/64),vramEtages:etages.map(p=>p.vram)});
}

function memoireEntrainement(c,profils,params,projection){
  if(c.stockage&&c.stockage!=='standard')return memoirePages(c,profils);
  const d=c.width, tokens=c.batch*c.contexte, phase=c.etage_actif>=0;
  const tetes=d>=256&&d%64===0?d/64:4;
  const distant=c.workers.trim().length>0;
  const conserveRelais=phase?c.etage_actif>0:distant||(!c.geler_llm&&c.etages>1);
  const paquet=Math.min(c.refresh,c.pas), table=c.vocab*d;
  const facteurMoments=c.adam8bit?2:8;
  const octetsCompact=c.moteur.endsWith('adafactor')?16/d:c.moteur.endsWith('4') ? 0.53125 : 1.03125;
  function moments(nombre,selection){
    if(c.moteur==='adamw'||c.geler_llm)return facteurMoments*nombre;
    const experts=selection.reduce((s,p)=>s+p.couches*p.experts*2*d*p.h,0);
    const stables=Math.min(nombre,selection.reduce((s,p)=>s+p.couches*(8*d+(p.h+2*d)*p.experts)+2*d,0));
    const compacts=c.moteur.startsWith('lion')?nombre-stables:Math.min(nombre-stables,experts);
    return 8*stables+octetsCompact*compacts+facteurMoments*(nombre-stables-compacts);
  }
  function scores(i){
    const a=c.attention_config, f=a.fenetres?.[i]??a.fenetres?.at(-1)??0;
    const pages=a.distantes?.[i]??a.distantes?.at(-1)??0;
    return 4*c.batch*tetes*c.contexte*(f?Math.min(c.contexte,f+(2+pages)*(a.page||256)):c.contexte);
  }
  const relaisRam=conserveRelais?(phase||distant?4:8)*tokens*d*paquet:0;
  const tranche=c.device==='cpu'?256:Math.max(256,Math.min(1024,Math.floor(128*1024**2/(4*c.vocab))));
  const logitsTranche=16*Math.min(tranche,tokens)*c.vocab;
  const lots=32*tokens*(phase?1:paquet), relaisVram=conserveRelais?8*tokens*d:0;

  const etages=profils.map(({couches,experts:e,top_k,poids:poidsBloc},i)=>{
    const maitre=i===0||!distant, proj=maitre?projection:0;
    const commun=table+proj+2*d*(c.etages-1);
    const local=poidsBloc+table+proj;
    const residents=phase?local:c.offload||distant?poidsBloc+commun:params;
    const entrainables=phase?local-(i>0?table:0):c.geler_llm?proj:residents-(maitre?0:table);
    const poids=4*residents+(proj?420*2**20:0);
    const optimiseur=moments(entrainables,phase||distant||c.offload?[profils[i]]:profils);
    const routes=e?Math.min(e,top_k):0;
    const bloc=tokens*(24*d+4*tetes+12*d+(e?20*routes*profils[i].h/3+(c.partage?6*profils[i].q:0):14*d)+12*e+16*routes);
    const activations=c.checkpointing?bloc+4*tokens*d*(couches-1):bloc*couches;
    const gradients=4*(phase?entrainables:c.geler_llm?proj:local);
    const etage=activations+logitsTranche+gradients+2*local+lots+relaisVram;
    const surcoutAttention=scores(i)*(1+(c.checkpointing?1:couches));
    const voisin=10*poidsBloc+bloc+4*tokens*d*(couches-1);
    return {i,poids,optimiseur,etage,vram:poids+optimiseur+etage,surcoutAttention,local,voisin};
  });
  if(!phase&&!distant&&!c.offload&&etages.length)picsGradient(c,etages,etages[0].poids+etages[0].optimiseur+lots+relaisVram);
  const actif=phase?etages[c.etage_actif]:null;
  if(actif&&c.etage_actif>0&&c.consolidation!==0&&(c.cycle_etages||c.cycle_sft_passages!==null)){
    const voisin=etages[c.etage_actif-1];
    actif.poids+=4*profils[c.etage_actif-1].poids;
    actif.etage+=voisin.voisin-4*profils[c.etage_actif-1].poids;
    actif.vram+=voisin.voisin;
  }
  const poidsGelesRam=actif?2*(params-actif.local):0;
  const prefixe=c.prefixe_bits?profils.slice(0,c.etage_actif).reduce((s,p)=>s+p.poids*(c.prefixe_bits/8+4/d),0):0;
  const residentCpu=actif?poidsGelesRam+actif.poids+actif.optimiseur+prefixe:0;
  const candidats=actif?[actif,...profils.slice(0,c.etage_actif).map((p,i)=>{
    const poids=2*p.poids, etage=4*tokens*d+4*tokens*d*Math.min(p.experts,p.top_k);
    return {i,poids,optimiseur:0,etage,vram:poids+etage,
      surcoutAttention:scores(i)};
  })]:distant?[etages[0]]:etages;
  const pic=candidats.reduce((a,b)=>a.vram>=b.vram?a:b);
  return ajouterJury(c,{...pic,relaisRam,residentCpu,poidsGelesRam,logitsTranche,
    poidsCheckpoint:actif?poidsGelesRam+4*actif.local:params*4,
    optimiseurCheckpoint:actif?actif.optimiseur:moments(c.geler_llm?projection:params,profils),
    vramEtages:etages.map(e=>e.vram)});
}

let suiviLR={cle:null,valeur:null,erreur:null}, minuteurLR;
function calibrageCourant(c){
  if(!c.width||!c.batch)return null;
  const demande={mode:c.mode,width:c.width,batch:c.batch,base:c.mode==='nouveau'?'':c.base};
  const cle=JSON.stringify(demande);
  if(suiviLR.cle!==cle){
    clearTimeout(minuteurLR);
    const suivi={cle,valeur:null,erreur:null};
    suiviLR=suivi;
    minuteurLR=setTimeout(async()=>{
      try{suivi.valeur=await api('lr',demande);}
      catch(e){suivi.erreur=e.message;}
      if(suivi===suiviLR)estimer();
    },120);
  }
  return suiviLR;
}

function lrScientifique(lr){return lr.toExponential(2).replace('.',',');}

const TOKENS_PAR_PARAMETRE = 20;

function socleDuModele(base){
  const visites=new Set();
  while(base?.type==='Fine-tuné'){
    if(visites.has(base.id))return null;
    visites.add(base.id);
    base=catalog.find(m=>m.id===base.origine);
  }
  return base;
}

function afficherProfil(c, base, total, actifs, tokens, sft){
  const sequentiel=c.etage_actif>=0;
  const socle=socleDuModele(c.mode==='nouveau'||c.mode==='greffe'?null:base);
  const mesure=socle?.tokens_vus ?? null;
  const cumulComparable=!sequentiel&&!(socle?.etage_actif>=0);
  const mesureComparable=cumulComparable?mesure:null;
  const exposition=c.mode==='nouveau'||c.mode==='greffe'?tokens:sft?mesureComparable:
    mesureComparable==null?null:mesureComparable+tokens;
  const ratio=exposition==null?null:exposition/total;
  const couverture=ratio==null?'Couverture du socle inconnue':
    ratio<5?'Budget très en dessous du repère':
    ratio<12?'Budget nettement sous le repère':
    ratio<TOKENS_PAR_PARAMETRE?'Budget proche du repère':'Budget au niveau du repère ou au-delà';
  const compact=actifs<75e6&&total<500e6;
  const grand=actifs>=350e6||total>=1e9;
  const gabarit=compact?'Capacité compacte':grand?'Capacité étendue':'Capacité intermédiaire';
  const horizon=compact?'Privilégie les continuations courtes et les motifs fréquents. Les tâches en plusieurs étapes restent à évaluer.':
    grand?'Davantage de capacité pour diversifier les sujets et les structures. Évalue la cohérence sur plusieurs étapes.':
      'Teste la cohérence sur des paragraphes courts et les fonctions simples avant de viser des tâches plus longues.';
  const lecture=sequentiel?'Le budget prévoit un seul étage. La projection ne couvre pas le modèle complet.':
    c.mode!=='nouveau'&&!base?'Sélectionne un checkpoint pour établir le profil de sa base.':
    ratio==null?'Le volume de pré-entraînement du socle reste à documenter.':
      ratio<12?(grand?'La capacité disponible est élevée au regard du budget. Vérifie les acquis avant d’augmenter la taille.':
        'Le plan donne peu d’exposition relative. Pour un budget fixe, compare avec un modèle plus compact.'):
      compact?'Le budget couvre davantage de répétitions par paramètre. Les tests révéleront les limites du petit gabarit.':
        'Le budget se rapproche d’un ordre de grandeur de pré-entraînement dense. Vérifie les acquis sur un jeu de tests séparé.';
  const corpus=c.hf_dataset.toLowerCase();
  const francais=/fra_latn|20231101\.fr|french/.test(corpus);
  const python=/python|magicoder/.test(corpus);
  const langages=c.hf_dataset.split(',').map(x=>indexGeneraliste.get(x.trim().split('=')[0])).filter(x=>x?.g==='Programmation');
  const code=python||/codeparrot|the-stack/.test(corpus);
  const departs=sequentiel?'Prévu pour l’étage '+c.etage_actif:sft?'Prévu pour l’adaptation':'Prévu pour le pré-entraînement';
  const uniforme=c.couches_etages||c.experts_etages
    ?parametresTexte({...c,couches_etages:null,experts_etages:null}):null;
  const lignes=[
    ['Gabarit du modèle texte',n(total/1e6)+' M au total · '+n(actifs/1e6)+' M actifs par token'],
    ...(uniforme ? [['Capacité par étage',
      'Écart face à un profil standard avec autant de couches et le maximum d’experts partout · '+
      n(100*(total/uniforme.total-1))+' % de paramètres au total · '+
      n(100*(actifs/uniforme.actifs-1))+' % de paramètres actifs. Le débit et les capacités restent à mesurer.']] : []),
    ...(c.mode==='greffe'?[['Initialisation','Étage 0 et tokenizer repris du checkpoint source. Les étages supérieurs commencent avec des poids neufs.']]:[]),
    [departs,n(tokens)+' tokens'],
    ['Tokens enregistrés pour le socle',mesure==null?'Non renseignés':n(mesure)+' · '+nomCourt(socle)
      +(socle.etage_actif>=0?' · compteur de phases séquentielles':'')],
    ['Comparaison au repère dense',ratio==null?'Indisponible':n(ratio)+' tokens par paramètre total · repère ≈ '+TOKENS_PAR_PARAMETRE
      +(sequentiel?' · phase seule':sft?' · socle mesuré':c.mode==='resume'?' · mesuré + prévu':' · budget prévu')],
    ['Français',francais?'Le mélange sélectionné inclut une source française. Évalue la fluidité sur des sujets tenus à l’écart.':
      'La part française reste à confirmer dans le corpus choisi.'],
    ['Programmation',langages.length?langages.map(l=>l.nom).join(', ')+' · teste chaque langage sur des exemples inédits.':python?'Le corpus indique du Python ou des exercices de programmation. Vérifie les réponses avec des tests.':
      code?'Le mélange contient du code. Mesure la part de Python et teste les fonctions générées.':
        'La présence et la diversité du Python restent à vérifier dans le corpus.'],
    ['Suivi des consignes',c.geler_llm?'Cette passe entraîne le projecteur vision. Évalue les réponses aux consignes sur le modèle de base.':sft?'Cette passe vise l’alignement. La qualité dépend du socle et des exemples de consignes-réponses.':
      'Le pré-entraînement vise la continuation. Évalue le suivi des consignes séparément, puis envisage un SFT.'],
  ];
  texteSiChange($('profil-resume'),gabarit+' · '+(sequentiel?'Budget d’un étage':couverture)
    +(ratio==null||sequentiel?'':' ('+n(ratio)+' tokens/param.)'));
  texteSiChange($('profil-lecture'),lecture);
  texteSiChange($('profil-horizon'),c.mode!=='nouveau'&&!base?'Le profil sera recalculé avec l’architecture du checkpoint.':horizon);
  htmlSiChange($('profil-reperes'),lignes.map(([k,v])=>'<dt>'+esc(k)+'</dt><dd>'+esc(v)+'</dd>').join(''));
}

$('profil-detail').onclick=()=>$('profil-dialog').showModal();

let mesurePasSft = {cle:null, bilan:null, etat:''}, cleHypotheseSft, minuteurCycleSft;

function sourceSftVide(){
  recitsActifs=false;experienceGradient=null;
  return {data:'',train_file:'',val_file:'',hf_dataset:'',streaming:false,atelier_corpus:null};
}
function estSft(c){
  return c.mode==='finetune'||(c.mode==='resume'&&catalog.find(m=>m.id===c.base)?.type==='Fine-tuné');
}
function demandePasSft(c){
  if(dossierChoisi)return null;
  if(!c.base||c.hf_dataset||c.vision||(!c.data&&!c.train_file))return null;
  return {base:c.base,mode:c.mode,data:c.data,train_file:c.train_file,val_file:c.val_file,
    text_field:c.text_field,contexte:c.contexte,extension:c.extension};
}

const PAS_MONTEE_LR_SFT=100;

function calculPasSft(c, bilan){
  const manuel=Number($('pas-sft-manuel').value);
  const fenetres=bilan?.fenetres??(Number.isSafeInteger(manuel)&&manuel>0?manuel:null);
  const fraction=Number($('pas-sft-passage').value);
  const pas=fenetres&&c.batch?Math.ceil(fenetres*fraction/c.batch):null;
  const tropCourt=pas!=null&&c.mode==='finetune'&&pas<=PAS_MONTEE_LR_SFT;
  return {fenetres,fraction,pas,tropCourt};
}

let ancienBudgetSft=null, cleBudgetSft='', minuteurSft;
function ajusterBudgetSft(c,cycle){
  const actif=estSft(c)&&!c.vision&&!c.parcours_int4;
  const demande=actif&&demandePasSft(c),cle=JSON.stringify(demande);
  const auto=$('sft-auto'), champs=form.elements;
  if(cleBudgetSft!==cle){
    auto.checked=true;cleBudgetSft=cle;
    clearTimeout(minuteurSft);minuteurSft=null;
  }
  $('sft-auto-zone').hidden=!demande||cycle;
  const suivi=!!demande&&!cycle&&auto.checked;
  if(!demande&&ancienBudgetSft){
    for(const k of ['pas','report'])if(c[k]===ancienBudgetSft.applique[k])
      c[k]=champs[k].value=ancienBudgetSft[k];
    ancienBudgetSft=null;
  }
  if(demande&&!cycle&&mesurePasSft.cle!==cle&&!minuteurSft){
    minuteurSft=setTimeout(()=>{
      minuteurSft=null;
      if(cleBudgetSft===cle&&mesurePasSft.cle!==cle)$('pas-sft-analyser').click();
    },350);
  }
  const bilan=demande&&mesurePasSft.cle===cle&&mesurePasSft.bilan;
  $('sft-garde').hidden=!(actif&&bilan?.exemples!=null&&!cycle&&c.etage_actif===-1&&!c.workers?.trim());
  $('sft-sonde').hidden=$('sft-garde').hidden||!!c.offload;
  const pas=bilan&&calculPasSft(c,bilan).pas;
  if(suivi&&pas&&pas<=Number(champs.pas.max)){
    ancienBudgetSft??={pas:c.pas,report:c.report};
    c.pas=champs.pas.value=pas;
    c.report=champs.report.value=Math.max(1,Math.min(50,Math.floor(pas/3)));
    ancienBudgetSft.applique={pas:c.pas,report:c.report};
  }
  champs.report.readOnly=suivi;
  $('pas-sft-appliquer').hidden=suivi||cycle;
  $('sft-guide').hidden=!actif;
  $('sft-hf-brut').hidden=$('sft-pretrain').hidden=actif;
  if(actif){
    texteSiChange($('sft-etat'),dossierChoisi?'Ce corpus est réservé au pré-entraînement. Dans Données, clique sur « Changer de source » pour choisir des dialogues.':
      bilan?.exemples!=null?'Seules les réponses et fins d’échange sont supervisées. Teste aussi une deuxième question dans le même fil.':
      bilan?'Texte brut détecté. Le modèle apprendra aussi les questions.':
      demande?(mesurePasSft.cle===cle&&mesurePasSft.etat||'Analyse du corpus en cours…'):
      'Prépare des dialogues dans Données. Pour apprendre les relances, inclus des échanges à plusieurs tours.');
    texteSiChange($('sft-volume'),bilan?[(bilan.exemples!=null?n(bilan.exemples)+' échanges':''),n(bilan.fenetres)+' fenêtres',n(c.pas)+' pas',n(c.pas*c.batch/bilan.fenetres)+' ×'].filter(Boolean).join(' · '):'');
  }
  const confirmation=$('sft-confirmer'),signature=JSON.stringify([cle,c.batch,c.pas,bilan?.fenetres]);
  if(confirmation.dataset.cle!==signature){confirmation.checked=false;confirmation.dataset.cle=signature;}
  return suivi;
}

function afficherCorpusPrets(c,base,actif){
  const disponibles=Object.values(presets).filter(p=>p.profil_local&&p.data);
  const zone=$('sft-disponibles'),liste=$('sft-choix-prets');
  zone.hidden=!actif||!disponibles.length||!!base?.cycle_rejeu;
  if(!actif)return;
  const courant=disponibles.find(p=>p.data===c.data);
  const nom=courant?.fiche[1]||c.hf_dataset||c.train_file||c.data;
  texteSiChange($('sft-actif'),[(base?nomCourt(base):''),nom?.split(/[\/]/).filter(Boolean).pop()].filter(Boolean).join(' · '));
  const cle=JSON.stringify([c.base,c.data,dossierChoisi,disponibles.map(p=>[p.data,p.fiche[1]])]);
  if(liste.dataset.cle===cle)return;
  liste.dataset.cle=cle;
  liste.replaceChildren();
  for(const p of disponibles.sort((a,b)=>Number(b.base===c.base)-Number(a.base===c.base))){
    const ligne=document.createElement('div'),titre=document.createElement('strong'),bouton=document.createElement('button');
    ligne.className='actions';titre.translate=false;titre.textContent=p.fiche[1];
    bouton.type='button';bouton.disabled=p===courant;
    bouton.textContent=bouton.disabled?'Corpus sélectionné':'Utiliser ces dialogues';
    bouton.onclick=()=>{
      if(dossierChoisi&&!confirm('Remplacer le corpus actif par les dialogues du profil SFT local ?'))return;
      if(dossierChoisi)conserverDossier('');
      $('sft-auto').checked=true;$('pas-sft-passage').value='1';
      $('preparation-supervisee').open=false;
      $('corpus-sft-selection').hidden=true;$('corpus-sft-etat').hidden=true;
      regler({...sourceSftVide(),data:p.data});
    };
    ligne.append(titre,bouton);
    if(p.meilleurs_poids){
      const complet=document.createElement('button');
      complet.type='button';
      complet.textContent='Appliquer la base et les réglages';
      complet.onclick=()=>{
        $('preset-recherche').value='';
        filtrerPresets();
        choixPreset.value=Object.keys(presets).find(k=>presets[k]===p);
        $('preset-appliquer').click();
      };
      const info=document.createElement('small');
      info.translate=false;
      const m=catalog.find(m=>m.id===p.base);
      info.textContent=[m?nomCourt(m):'', 'meilleur.pt · '+p.pas_source,'Batch '+p.batch,'LR '+p.lr].join(' · ');
      ligne.append(info,complet);
    }
    liste.append(ligne);
  }
}

function afficherAidePasSft(c, base){
  const sft=c.mode==='finetune'||(c.mode==='resume'&&base?.type==='Fine-tuné');
  $('aide-pas-sft').hidden=!sft;
  if(!sft)return null;

  const demande=demandePasSft(c), cle=JSON.stringify(demande), mesure=mesurePasSft.cle===cle?mesurePasSft:null;
  const bilan=mesure?.bilan;
  const cleHypothese=JSON.stringify([demande,c.base,c.contexte,c.hf_dataset,c.hf_config,c.hf_split,c.hf_rows,c.streaming,$('source').value]);
  if(cleHypotheseSft!==undefined&&cleHypotheseSft!==cleHypothese)$('pas-sft-manuel').value='';
  cleHypotheseSft=cleHypothese;
  const {fenetres,fraction,pas,tropCourt}=calculPasSft(c,bilan);
  const actions=$('pas-sft-appliquer');
  $('pas-sft-analyser').hidden=$('source').value==='hf';
  $('pas-sft-analyser').disabled=!demande||Boolean(mesure?.encours);
  $('pas-sft-manuel-label').hidden=Boolean(bilan);
  actions.disabled=!pas||pas>Number(form.elements.pas.max);
  actions.textContent=pas?'Appliquer '+n(pas)+' pas':'Appliquer les pas';
  $('pas-sft-corpus-plus-grand').hidden=!tropCourt;
  texteSiChange($('pas-sft-mesure'),mesure?.etat||(bilan
    ? n(bilan.fenetres)+' fenêtres encodables · '+n(bilan.tokens)+' tokens'
      +(bilan.exemples!=null?' · '+n(bilan.exemples)+' échanges complets retenus':'')
      +(bilan.ignorees?' · '+n(bilan.ignorees)+(bilan.exemples!=null?' échanges filtrés':' fenêtres filtrées'):'')
      +(bilan.tronques?' · '+n(bilan.tronques)+' réponses tronquées':'')
    : 'Analyse le corpus local ou saisis le nombre de fenêtres après tokenisation. Une fenêtre peut contenir plusieurs extraits de conversation.'));
  texteSiChange($('pas-sft-resultat'),pas
    ? n(pas)+' pas pour '+n(fraction)+' passage(s) · '+n(pas*c.batch)+' fenêtres tirées'
      +(bilan?' · environ '+n(Math.round(pas*c.batch*bilan.tokens/bilan.fenetres))+' tokens':'')
      +' · Réglage actuel équivalent à '+n(c.pas*c.batch/fenetres)+' passage(s).'
    : '');
  const decision=$('pas-sft-decision');
  decision.classList.toggle('danger',tropCourt);
  texteSiChange(decision,tropCourt
    ? 'Essai court. Le taux d’apprentissage monte pendant 100 pas. Pour davantage de mises à jour, réduis le batch ou ajoute des dialogues variés. Évite de répéter les mêmes réponses.'
    : pas?'Ce budget dépasse la montée du LR pour un nouveau SFT. La qualité se vérifie sur des consignes inédites.':'');
  if(c.mode==='resume')texteSiChange(decision,'');
  texteSiChange($('pas-sft-note'),pas
    ? (c.streaming||c.hf_dataset?'Pour Hugging Face, cette estimation dépend du volume saisi.':
      bilan?.exemples!=null?'En SFT masqué, Syncro parcourt les fenêtres dans un ordre aléatoire avant de remélanger le corpus.':
      'Ce repère dépend du nombre de fenêtres utilisables dans le corpus.')
      +(pas>Number(form.elements.pas.max)?' Choisis une fraction plus petite pour rester dans la plage du champ Pas.':'')
    : 'Le nombre de pas dépend du corpus SFT et de la taille du batch.');
  return bilan||null;
}

$('pas-sft-analyser').onclick=async()=>{
  const demande=demandePasSft(config());
  if(!demande)return;
  const requete={cle:JSON.stringify(demande),bilan:null,etat:'Tokenisation du corpus avec le tokenizer de la base…',encours:true};
  mesurePasSft=requete;
  estimer();
  try{
    requete.bilan=await api('sft/corpus',demande);
    requete.etat='';
  }catch(e){requete.etat=e.message;}
  finally{
    requete.encours=false;
    if(mesurePasSft===requete)estimer();
  }
};
$('pas-sft-appliquer').onclick=()=>{
  const c=config(), mesure=mesurePasSft.cle===JSON.stringify(demandePasSft(c))?mesurePasSft.bilan:null;
  const {pas,tropCourt}=calculPasSft(c,mesure);
  if(!Number.isSafeInteger(pas)||pas<1||pas>Number(form.elements.pas.max))return;
  form.elements.pas.value=pas;
  estimer();
};

action('pas-sft-corpus-plus-grand',async()=>{
  const actif=config();
  const profil=$('corpus-sft-profil').value;
  const q=new URLSearchParams({actuel:actif.data,profil});
  const r=await api('sft/corpus/plus-grand?'+q);
  if(config().base!==actif.base||config().data!==actif.data||$('corpus-sft-profil').value!==profil)return;
  source('data');
  form.elements.data.value=r.dossier;
  $('pas-sft-passage').value='1';
  await $('pas-sft-analyser').onclick();
});

let chinchillaReprise={cle:null,bilan:null};
function mesuresChinchillaReprise(modele){
  const cle=JSON.stringify([modele.id,modele.pas]);
  if(chinchillaReprise.cle!==cle){
    const demande={cle,bilan:null};
    chinchillaReprise=demande;
    api('chinchilla?modele='+encodeURIComponent(modele.id)).then(bilan=>{
      if(chinchillaReprise!==demande)return;
      demande.bilan=bilan;
      estimer();
    }).catch(()=>{});
  }
  return chinchillaReprise.bilan;
}

const pasConsolidation=pas=>Math.max(1,Math.round(pas/20));
$('mode-consolidation').onchange=()=>{
  if($('mode-consolidation').value==='manuel'&&!form.elements.consolidation.valueAsNumber)
    form.elements.consolidation.value=pasConsolidation(+form.elements.pas.value);
  estimer();
};
function expliquerAutomatismes(c,cycle,estimations,gpu){
  const auto=c.consolidation===null;
  const pas=auto?pasConsolidation(c.pas):c.consolidation;
  form.elements.consolidation.max=c.pas;
  const paires=estimations.slice(1);
  const aRisque=gpu?paires.flatMap((m,i)=>m.vram>.85*gpu.libre?['E'+i+' + E'+(i+1)]:[]):[];
  const pic=Math.max(0,...paires.map(m=>m.vram));
  const memoire=c.device==='cpu'?'Exécution sur CPU.':('Pic estimé avec deux étages · '+(pic<.01*2**30?'< 0,01 Gio':gio(pic))+'. '+
    (aRisque.length?(auto?'Paires susceptibles d’être ignorées':'Mémoire à risque')+' · '+aRisque.join(', ')+'.':
    auto?'Marge de 15 % vérifiée à chaque phase.':'Aucune désactivation automatique en mode manuel.'));
  const impact=!cycle?'Hors cycle':!paires.length?'Un seul étage, aucune paire.':
    $('mode-consolidation').value==='non'?'Chaque étage apprend seul. Le précédent reste gelé, ce qui réduit le pic de mémoire.':
    !(pas>0&&Number.isInteger(pas)&&pas<=c.pas)?'Choisis entre 1 et '+n(c.pas)+' pas par phase.':
    'Après E0, '+n(pas)+' pas conjoints en fin de phase sur '+n(c.pas)+' ('+n(100*pas/c.pas)+' %). '+
      'Sur le cycle, '+n(pas*paires.length)+' pas à deux inclus dans les '+n(c.pas*c.etages)+' pas prévus. '+memoire;
  texteSiChange($('impact-consolidation'),impact);
  if(c.stockage!=='standard'){
    form.elements.controleur_auto.disabled=c.etages<3||(!c.reprise_pages&&!!c.construction_int4);
    texteSiChange($('impact-controleur'),!c.reprise_pages&&c.construction_int4&&c.etages>1?'Entraîne les étages supérieurs avant de calibrer le contrôleur.':c.etages<3?'À partir de trois étages, E1 peut proposer une sortie avant le dernier étage.':
      c.controleur_auto?'En fin de run, le CPU utilise jusqu’à 2 048 tokens de validation. Les derniers blocs vérifient les décisions. Il faut au moins 512 tokens. Le résultat est lié à cette sauvegarde.':'Aucune calibration automatique. Tu pourras fournir un extrait dans le banc d’essai.');
    return;
  }
  const possible=c.etages>=3&&(cycle||c.etage_actif<0||c.etage_actif===c.etages-1);
  form.elements.controleur_auto.disabled=!possible;
  texteSiChange($('impact-controleur'),c.etages<3?'Il faut au moins trois étages pour sortir avant le dernier.':
    !possible?'La calibration sera disponible à la phase du dernier étage.':
    !c.controleur_auto?'Aucune calibration pendant ce run. Tu pourras fournir un texte dans le banc d’essai.':
    'À chaque validation après apprentissage'+(cycle?' de la dernière phase':'')+', le checkpoint reçoit son contrôleur. Aucun texte supplémentaire à fournir.');
}
function remplissageObserve(m){
  const r=m?.recette;
  if(!m?.pas||!m.tokens_vus||!r?.batch||!m.config.contexte||m.type==='Fine-tuné')return null;
  const taux=m.tokens_vus/(m.pas*r.batch*m.config.contexte);
  return taux>0&&taux<=1?taux:null;
}
function fluxComparable(c,m){
  const r=m.recette;
  return remplissageObserve(m)&&m.config.contexte===c.contexte&&m.config.vocab===c.vocab&&
    r.batch===c.batch&&r.seed===c.seed&&r.hf_dataset?.replace(/\s/g,'')===c.hf_dataset.replace(/\s/g,'')&&
    (r.hf_config||'')===(c.hf_config||'')&&r.hf_split===c.hf_split&&r.text_field===c.text_field&&
    r.hf_rows===c.hf_rows&&r.streaming===c.streaming;
}
function estimerRemplissage(c,cycle){
  const flux=!c.parcours_int4&&c.hf_dataset&& !c.vision && (c.streaming||/[=,]/.test(c.hf_dataset))&&
    (c.mode==='nouveau'||c.mode==='resume'&&catalog.find(m=>m.id===c.base)?.type!=='Fine-tuné');
  const ref=flux&&!c.atelier_corpus&&$('fill-auto').checked&&catalog.find(m=>fluxComparable(c,m));
  const taux=c.atelier_corpus?.packing?1:ref?remplissageObserve(ref):Math.max(.01,Math.min(1,Number($('fill').value)/100));
  $('fill-auto').disabled=!!c.atelier_corpus;
  $('fill').disabled=Boolean(ref||c.atelier_corpus?.packing);
  $('fill').parentElement.hidden=Boolean(ref);
  $('budget-flux').hidden=!flux&&!c.atelier_corpus;
  const origine=c.atelier_corpus?.packing?'Fenêtres complètes · EOS inclus':ref?'Mesure de '+nomCourt(ref):'Hypothèse du simulateur';
  const info=origine+' · '+n(taux*100)+' % de remplissage, soit '+n(taux*c.contexte)+' tokens par fenêtre.';
  $('origine-volume').dataset.resume=info;
  texteSiChange($('origine-volume'),c.atelier_corpus?info+' Découpage après tokenisation.':info+' Le flux texte découpe les documents en blocs de '+n(c.contexte)+' caractères avant tokenisation. Le contexte est un maximum en tokens.');
  const cible=$('cible-tokens').valueAsNumber;
  const phases=cycle&&!c.cycle_memes_lots?c.etages:1;
  const pas=Math.ceil(cible/(c.batch*c.contexte*taux*phases));
  const bouton=$('appliquer-pas-tokens');
  bouton.disabled=!(Number.isSafeInteger(cible)&&cible>0&&pas>0&&pas<=Number(form.elements.pas.max));
  bouton.textContent=bouton.disabled?'Saisis un objectif':'Appliquer '+n(pas)+' pas'+(cycle?' par étage':'');
  bouton.onclick=()=>{form.elements.pas.value=pas;estimer();};
  return taux;
}
$('cible-tokens').oninput=$('fill-auto').onchange=estimer;
$('type-reseau').onchange=()=>{
  const e=form.elements.experts;
  if(+e.value)e.dataset.dernier=e.value;
  e.value=$('type-reseau').value==='dense'?0:Math.max(+(e.dataset.dernier||8),+form.elements.top_k.value);
  e.dispatchEvent(new Event('input',{bubbles:true}));
};
function trMateriel(fr,en){return document.documentElement.lang==='en'?en:fr;}
function tailleLibre(g){
  return (g.libre/2**30).toLocaleString(document.documentElement.lang,{maximumFractionDigits:2})+trMateriel(' Gio libres',' GiB free');
}
function ramProjet(c,m){
  // Sur CPU, compter aussi le travail normalement placé sur GPU. Estimation prudente.
  return m.residentCpu+m.relaisRam+(c.device==='cpu'?m.vram:0);
}
function descriptionMachine(device,cartes,aux,t){
  if(!cartes)return t('Détection en cours…','Detecting hardware…');
  if(!cartes.length)return t('Aucun GPU CUDA détecté. Le processeur entraîne le modèle et lance les tests dans la même RAM.','No CUDA GPU detected. Training and checks share CPU and system memory.');
  const principale=cartes.find(g=>'cuda:'+g.index===device);
  const cible=principale?.nom||'CPU';
  return t('Entraînement sur ','Training on ')+cible+t(' · tests compatibles sur ',' · supported checks on ')+(aux?.nom||'CPU')+'. '+
    (cartes.length===1?t('Une seule carte. Les tests sur CPU laissent sa mémoire disponible pour le modèle.','One GPU. CPU checks leave its memory available for the model.'):
    t('Chaque carte a sa propre mémoire. Les capacités ne s’additionnent pas.','Each GPU has its own memory. Capacities do not add up.'));
}
function cibleFabrique(){
  const choix=$('fab-device').value;
  if(choix!=='auto')return choix;
  if(telemetrie?.run?.actif)return cibleAux(principale(),'auto');
  return telemetrie?.ressources?.gpu?.length?'auto':'cpu';
}
function afficherMateriel(liste){
  const t=trMateriel,solo=liste.length<2,cpu=!liste.length,run=telemetrie?.run;
  for(const id of ['devices','auto-materiel','chat-device','jury-appareil','gpu-aux'])
    $(id).closest('label').hidden=id==='gpu-aux'?solo:cpu;
  $('aide-aux').hidden=solo;
  const host=contexteHote?.distant?t('Serveur du Studio','Studio server'):t('Station locale','Local workstation');
  texteSiChange($('host-info'),host+' · '+(cpu?t('CPU uniquement · la mémoire de travail est la RAM.','CPU only · system RAM is the working memory.'):
    liste.map(g=>g.nom+' ('+tailleLibre(g)+')').join(' · ')));
  const action=run?.actif?t('Entraînement en cours sur ','Training on ')+principale()+t(' · évaluations périodiques sur ',' · periodic checks on ')+(run.auxiliaire||'cpu'):
    t('Aucun entraînement en cours.','No training in progress.');
  texteSiChange($('run-hardware'),host+' · '+action);
  const fab=cibleFabrique(),sel=$('fab-device'),f=$('fab-form').elements;
  sel.closest('label').hidden=cpu;
  texteSiChange($('fab-device-title'),t('Filtrage local · prochain démarrage ou reprise','Local filtering · next start or resume'));
  texteSiChange(sel.options[0],t('Automatique','Automatic'));
  const nom=liste.find(g=>'cuda:'+g.index===fab)?.nom||fab;
  const actif=f.semantique.checked||(f.mode.value==='intelligent'&&f.classifieur.checked);
  const conseil=fab===principale()&&run?.actif&&fab!=='cpu'?
    t('Attention, ce GPU entraîne déjà le modèle. Le partage peut épuiser sa mémoire.','This GPU is already training. Sharing it may exhaust its memory.'):
    fab==='auto'?t('Au repos, le classement peut utiliser jusqu’à deux GPU. Choisis une seule carte pour laisser les autres libres.','While idle, scoring can use up to two GPUs. Pick one to leave the others free.'):
    t('Cible des encodeurs locaux · ','Local encoder target · ')+nom+(fab==='cpu'?'.':t('. Si la mémoire manque, seul le CPU prend le relais.','. If memory runs low, only the CPU takes over.'));
  texteSiChange($('fab-gpu'),(!contexteHote?.fabrique_placement?t('Redémarre le Studio après ton entraînement pour activer ce choix. ','Restart Studio after training to enable this choice. '):'')+conseil+' '+(!actif?t('Aucun encodeur actif. Active le classificateur en mode Intelligent ou la similarité pour utiliser ce réglage. ','No encoder enabled. Enable the classifier in Intelligent mode or similarity to use this setting. '):'')+
    t('Le réseau télécharge les textes. Le CPU applique les règles. Ce choix ne déplace ni le juge externe ni une tâche en cours.','The network fetches texts. Rules run on CPU. This does not move the external judge or a running job.'));
  texteSiChange($('chat-hardware'),t('Tests de compréhension · ','Comprehension checks · ')+appareilAux());
  texteSiChange($('chat-explication'),cpu?t('Les poids et la mémoire du texte partagent la RAM. Raccourcis le texte si elle manque.','Weights and text share system RAM. Shorten the text if memory runs low.'):
    t('En automatique, ','In automatic mode, ')+(solo?t('le GPU peut générer au repos. Pendant l’entraînement, le CPU prend le relais.','the GPU can generate while idle. During training the CPU takes over.'):
    t('le Studio privilégie le GPU auxiliaire et évite la carte qui entraîne le modèle.','Studio prefers the auxiliary GPU and avoids the training GPU.'))+
    t(' Si la mémoire disponible ne suffit pas, la génération passe sur CPU.',' If memory is insufficient, generation falls back to CPU.'));
}
function choixAux(){return $('gpu-aux').value||'auto';}
function cibleAux(principal,choix=choixAux()){
  const cartes=telemetrie?.ressources?.gpu||[];
  const g=cartes.filter(g=>'cuda:'+g.index!==principal&&g.libre>=2**30&&
    ((choix==='auto'&&(g.utilisation??0)<90)||choix==='cuda:'+g.index)).sort((a,b)=>b.libre-a.libre)[0];
  return g?'cuda:'+g.index:'cpu';
}
function principale(){
  const cible=telemetrie?.run?.actif&&telemetrie.run.device||$('devices').value;
  return cible==='cuda'?'cuda:0':cible;
}
function appareilAux(){return cibleAux(principale());}
function cartesAux(liste){
  const sel=$('gpu-aux'),sig=JSON.stringify(liste.map(g=>[g.index,g.nom]));
  if(sel.dataset.sig!==sig){
    sel.dataset.sig=sig;sel.length=2;
    for(const g of liste)sel.add(new Option('GPU '+g.index+' · '+g.nom,'cuda:'+g.index));
    const avant=localStorage.getItem('synchro-gpu-aux');
    if([...sel.options].some(o=>o.value===avant))sel.value=avant;
  }
  for(const o of sel.options)o.disabled=o.value===$('devices').value&&o.value!=='cpu';
  if(liste.length<2||sel.selectedOptions[0]?.disabled)sel.value='auto';
  for(const id of ['collab-gpu','jury-appareil','fab-device']){
    const el=$(id);
    if(el.dataset.sig===sig)continue;
    const avant=el.dataset.sig?el.value:id==='fab-device'?localStorage.getItem('synchro-fab-device'):null;
    el.dataset.sig=sig;
    el.length=id==='collab-gpu'?1:2;
    for(const g of liste)el.add(new Option('GPU '+g.index+' · '+g.nom,'cuda:'+g.index));
    el.value=[...el.options].some(o=>o.value===avant)?avant:id==='collab-gpu'?appareilAuto(liste):id==='fab-device'&&avant?.startsWith('cuda:')?'cpu':'auto';
  }
  const run=telemetrie?.run,t=trMateriel;
  const role=g=>!run?.actif?'':'cuda:'+g.index===principale()?t('Entraînement · ','Training · '):'cuda:'+g.index===run.auxiliaire?t('Assistance · ','Assistance · '):'';
  htmlSiChange($('gpu-suivi'),liste.map(g=>'<div class="panel"><b>GPU '+g.index+' · '+esc(g.nom)+'</b><p>'+role(g)+tailleLibre(g)+(g.utilisation==null?'':t(' · calcul ',' · load ')+n(g.utilisation)+' %')+'</p><div class="meter"><div style="width:'+100*(1-g.libre/g.total)+'%"></div></div></div>').join(''));
  afficherMateriel(liste);
}
$('fab-device').onchange=()=>{
  localStorage.setItem('synchro-fab-device',$('fab-device').value);
  afficherMateriel(telemetrie.ressources.gpu);
};
$('fab-form').addEventListener('change',()=>{if(telemetrie?.ressources)afficherMateriel(telemetrie.ressources.gpu);});
$('gpu-aux').onchange=()=>{localStorage.setItem('synchro-gpu-aux',choixAux());estimer();planChat();};
function appareilAuto(liste){
  const gpu=[...liste].sort((a,b)=>b.total-a.total||b.libre-a.libre)[0];
  return gpu?'cuda:'+gpu.index:'cpu';
}
$('devices').addEventListener('change',()=>{$('auto-materiel').checked=false;cartesAux(telemetrie?.ressources?.gpu||[]);});
$('auto-materiel').onchange=()=>{
  if($('auto-materiel').checked)$('devices').value=appareilAuto(telemetrie?.ressources?.gpu||[]);
  cartesAux(telemetrie?.ressources?.gpu||[]);estimer();
};
function traceLR(valeurs){
  const max=Math.max(...valeurs,1e-12);
  const pts=valeurs.map((v,i)=>(500*i/Math.max(1,valeurs.length-1)).toFixed(1)+','+(58-54*v/max).toFixed(2)).join(' ');
  return '<svg viewBox="0 0 500 64" width="100%" height="84" preserveAspectRatio="none" aria-hidden="true"><path d="M0 58H500" stroke="#64748b"/><polyline fill="none" stroke="#56d9bd" stroke-width="2" points="'+pts+'"/></svg>';
}
function simulerTauxPages(c){
  const t=langageModele,f=form.elements,pagine=c.stockage!=='standard';
  $('lr-pages').hidden=!pagine;
  for(const el of $('lr-pages').querySelectorAll('input,select'))el.disabled=!pagine;
  if(!pagine)return [];
  const page=espacesPages[c.volume_pages]?.reprises?.[c.reprise_pages];
  const reprise=page&&!c.couture&&!c.parcours_int4&&!c.construction_int4?.ajout&&!c.atelier_corpus;
  const ancien=reprise&&page.calendrier_pages?.phase?.[0]===(c.construction_int4?.actif??-1)?page.calendrier_pages:null;
  const plan=c.parcours_int4&&c.lr_plan!=='fixe'?'cosinus':c.lr_plan==='auto'?
      (ancien?.plan==='fixe'||(reprise&&!page.calendrier_pages)?'fixe':'plateau'):c.lr_plan;
  const fixe=plan==='fixe', plateau=plan==='plateau';
  for(const k of ['lr_chauffe','lr_fin'])f[k].closest('label').hidden=fixe;
  for(const k of ['lr_patience','lr_reduction'])f[k].closest('label').hidden=!plateau;
  const base=c.lr||.00006,nouveau=Math.max(1,c.paliers?.[0]?.pas||c.pas),suite=ancien&&ancien.base===base&&ancien.plan===plan;
  const duree=suite?ancien.duree:nouveau,offset=suite?page.step-ancien.debut:0;
  const chauffe=fixe?0:suite?ancien.chauffe:reprise?0:Math.min(Math.max(1,duree-1),c.lr_chauffe<0?Math.max(1,Math.min(500,Math.floor(duree*.05+.5))):c.lr_chauffe);
  const pic=suite?ancien.plafond:ancien&&!fixe?Math.min(base,ancien.dernier):base;
  const fin=suite?ancien.fin:c.lr_fin;
  const taux=k=>{
    if(fixe)return base;
    if(k<=chauffe)return pic*k/chauffe;
    const x=Math.min(1,(k-Math.max(1,chauffe))/Math.max(1,duree-Math.max(1,chauffe)));
    return pic*Math.max(fin,(suite?ancien.facteur:1)*(fin+(1-fin)*(1+Math.cos(Math.PI*x))/2));
  };
  for(const k of ['lr_chauffe','lr_fin'])f[k].disabled=fixe||!!suite;
  const serie=Array.from({length:101},(_,i)=>taux(offset+1+Math.round(i*(nouveau-1)/100)));
  const debut=serie[0],format=v=>v.toExponential(3);
  texteSiChange($('lr-conseil'),(fixe?t('Même taux à chaque pas.','Same rate at every step.'):
    suite?t('Reprise du calendrier enregistré. La montée et le plancher restent ceux du checkpoint.','Resuming the saved schedule with the original warm-up and floor.'):
    t('Monte progressivement pour éviter une première correction brutale, puis diminue pour affiner. Montée en pas · ','Warm up to avoid a large first update, then decay to refine the model. Warm-up steps · ')+chauffe+
    t(' · 0 désactive la montée. Un plancher de 0,25 garde un quart du pic.',' · 0 skips warm-up. A 0.25 floor keeps a quarter of the peak.'))+
    (plateau?t(' Si la perte de validation ne baisse pas de plus de 0,1 % pendant le nombre de contrôles indiqué, le facteur réduit le taux. 0,5 le divise par deux.',' If validation loss fails to improve by more than 0.1% over the chosen checks, the factor reduces the rate. 0.5 halves it.'):'')+
    (c.parcours_int4?t(' Contexte long · aperçu du premier palier. Chaque palier redémarre sans détection de plateau.',' Long context · first stage preview. Each context stage starts its own schedule without plateau detection.'):''));
  htmlSiChange($('lr-apercu'),'<b>'+t('Poids communs · premier et dernier pas estimés','Shared weights · estimated first and last steps')+'</b>'+traceLR(serie)+format(debut)+' → '+format(serie.at(-1))+' · '+t('hors futures baisses sur plateau','excluding future plateau reductions'));
  return [[t('Premier pas · commun / Lion / routeurs','First step · shared / Lion / routers'),[debut,debut*c.lr_lion,debut*c.lr_routeur].map(format).join(' / ')],
          [t('Taux final estimé · commun','Estimated final rate · shared'),format(serie.at(-1))]];
}
function afficherTauxPages(lignes,direct){
  const t=langageModele,zone=$('lr-telemetrie'),a=direct||lignes.at(-1)?.taux_pages;
  zone.hidden=!a;
  if(!a)return;
  const valeurs=lignes.map(l=>l.taux_pages?.commun).filter(Number.isFinite);
  const fmt=v=>v.toExponential(3);
  htmlSiChange(zone,'<strong>'+t('Taux appliqués · dernier pas du paquet','Applied rates · last step in packet')+'</strong>'+
    tiles([[t('Poids communs','Shared weights'),fmt(a.commun)],['Lion',fmt(a.lion)],[t('Routeurs','Routers'),fmt(a.routeur)],[t('Prochain pas · commun','Next step · shared'),fmt(a.suivant)]])+
    (valeurs.length>1?traceLR(valeurs):'')+'<small>'+t('Évolution des poids communs · un point par paquet. ','Shared rate · one point per packet. ')+
    (a.plan==='plateau'?t('Contrôles sans progrès · ','Checks without improvement · ')+a.stagnation+' / '+(a.patience??'—')+t(' · réductions · ',' · reductions · ')+a.baisses:
      a.plan==='fixe'?t('Taux constant','Constant rate'):t('Décroissance cosinus','Cosine decay'))+'</small>');
}
function estimer(){
  const c=config(), b=catalog.find(r=>r.id===c.base), d=c.width;
  const dense=!c.experts;
  $('type-reseau').value=dense?'dense':'moe';
  $('type-reseau').disabled=form.elements.experts.disabled;
  for(const key of ['experts','top_k'])form.elements[key].closest('label').hidden=dense&&$('profil-etages').value==='uniforme';
  texteSiChange($('type-impact'),dense?'Dense · chaque token utilise toutes les transformations de sa couche.':'MoE · chaque couche à experts sélectionne ses spécialistes par token. Le Top-K fixe leur nombre.');
  form.elements.contexte_direct.disabled=!!(c.reprise_pages||(b&&c.mode!=='nouveau'));
  form.elements.contexte_direct.checked=c.contexte_direct;
  form.elements.porte_contexte.closest('label').hidden=!c.contexte_direct;
  const experiences=[c.controleur_auto&&'contrôleur',c.collectif&&'arbitrage',c.porte_contexte&&'contexte adaptatif',!c.contexte_direct&&'sans réinjection',c.moteur!=='adamw'&&c.moteur].filter(Boolean);
  texteSiChange($('lab-actifs'),experiences.length?' · '+experiences.join(' · '):'');
  afficherLong(c);
  $('kernel-ops').hidden=c.kernels.mode==='standard';
  texteSiChange($('kernel-info'),($('kernel-mode').value==='auto'?langageModele(
    'Automatique · adaptatif sur NVIDIA Ampere ou plus récent avec Triton, en local sans compilation. Sinon, standard. ',
    'Automatic · adaptive on local Ampere or newer NVIDIA GPUs with Triton and compilation off. Otherwise standard. '):'')+langageModele(explicationsKernels[c.kernels.mode],window.synEnglish?.[explicationsKernels[c.kernels.mode]]||explicationsKernels[c.kernels.mode]));
  const a=c.attention_config, h=d>=256&&d%64===0?d/64:4;
  form.elements.adam8bit.disabled=c.moteur.startsWith('lion');
  $('palier-long').disabled=!!c.reprise_pages||c.contexte>=1048576||!['nouveau','resume','finetune'].includes(c.mode);
  $('bilan-long').textContent=(a.kv_heads&&h%a.kv_heads?'Têtes KV incompatibles · choisir un diviseur de '+h:
    h+' têtes de requête · '+(a.kv_heads||h)+' KV · '+n(c.contexte)+' tokens · interpolation ×'+n(a.facteur||1));
  verifierApercu(c);
  const cycleSft=c.cycle_sft_passages!==null, cycle=c.cycle_etages||cycleSft;
  $('cycle-etages-info').hidden=!cycle;
  texteSiChange($('cycle-etages-info'),cycleSft
    ? 'Cycle SFT sur corpus local. Studio calcule les pas à partir du nombre de fenêtres, des passages et du batch.'
    : c.cycle_memes_lots
    ? 'Le cycle lit un seul bloc en streaming et le rejoue à chaque étage. Le cycle suivant lit le bloc suivant.'
    : 'Le champ Pas s’applique à chaque étage. Studio avance dans le flux avant de passer au suivant.');
  const adaptationLocale=estSft(c)&&!c.vision;
  afficherCorpusPrets(c,b,adaptationLocale);
  const batch=form.elements.batch, labelBatch=batch.closest('label');
  if(adaptationLocale!== (batch.type==='number')){
    batch.type=adaptationLocale?'number':'range';
    labelBatch.querySelector('output').hidden=adaptationLocale;
    if(adaptationLocale)form.elements.pas.closest('label').after(labelBatch);
    else form.elements.lr.closest('.fields').prepend(labelBatch);
  }
  const suiviSft=ajusterBudgetSft(c,cycleSft);
  const corpusSft=afficherAidePasSft(c,b);
  form.elements.pas.readOnly=suiviSft||cycleSft||!!c.parcours_int4;
  form.elements.batch.readOnly=!!c.parcours_int4?.auto;
  for(const k of ['pas','batch']){
    const e=form.elements[k];
    if(c.parcours_int4&&(k==='pas'||c.parcours_int4.auto)){
      e.dataset.origine??=e.value;
      e.value=c[k];
    }else if(e.dataset.origine!==undefined){
      e.value=e.dataset.origine;
      delete e.dataset.origine;
    }
  }
  clearTimeout(minuteurCycleSft);
  if(cycleSft){
    const demande=demandePasSft(c);
    if(demande&&mesurePasSft.cle!==JSON.stringify(demande))
      minuteurCycleSft=setTimeout(()=>$('pas-sft-analyser').onclick(),300);
    const pas=b?.cycle_rejeu?.sft&&c.mode==='resume'?b.cycle_rejeu.pas:
      corpusSft?Math.ceil(corpusSft.fenetres*c.cycle_sft_passages/c.batch):null;
    if(pas)c.pas=form.elements.pas.value=pas;
  }
  const palierContexte=$('contexte-palier');
  palierContexte.disabled=form.elements.contexte.disabled;
  palierContexte.value=Math.round(Math.log2(Math.max(8,c.contexte)));
  palierContexte.setAttribute('aria-valuetext',n(c.contexte)+' tokens');
  document.querySelectorAll('.controls output').forEach(o=>{
    const saisie=o.parentElement.nextElementSibling;
    o.textContent=n(c[saisie.name]??saisie.value);
  });
  if(!d || !c.layers || !c.batch) return;
  const panneau=$('couture-estimation');
  panneau.hidden=!c.couture;
  $('profondeur').disabled=!!c.couture;
  if(c.couture){
    const t=langageModele;
    texteSiChange(panneau,obstacleCouture(unifie.find(x=>x.id===$('base').value))||
      t('Couture globale · ','Global alignment · ')+n(c.etages)+t(' étages · ',' stages · ')+n(c.pas)+t(' pas supplémentaires · ',' extra steps · ')+n(c.batch*c.contexte*c.pas)+
      t(' positions maximum. Départ proposé autour de 10 M pour mesurer le gain. Le taux automatique de 0,00002 limite les corrections. Ajuste les pas et le taux dans Budget. Compare sur les mêmes textes de validation.',' positions at most. Start around 10M to measure the benefit. The automatic rate of 0.00002 keeps updates small. Adjust steps and rate in Budget. Compare on the same validation texts.'));
  }
  const suivi=!c.couture&&c.stockage==='standard'?calibrageCourant(c):null;
  const recommandation=suivi?.valeur;
  if(c.lr_auto&&recommandation&&c.stockage==='standard'){
    c.lr=recommandation.lr;
    form.elements.lr.value=Number(c.lr.toPrecision(6));
  }
  const conseilLR=c.couture?'2e-5':c.stockage!=='standard'?'6e-5':recommandation
    ? lrScientifique(recommandation.lr)+' · plage indicative '+lrScientifique(recommandation.minimum)+
      ' à '+lrScientifique(recommandation.maximum)
    : suivi?.erreur || 'Calcul en cours…';
  if(c.couture&&c.lr_auto)form.elements.lr.value=c.lr=0.00002;
  else if(c.stockage!=='standard'&&c.lr_auto)form.elements.lr.value=c.lr=0.00006;
  const estimationLR=simulerTauxPages(c);
  const {profils,total,actifs}=parametresTexte(c);
  const individuel=$('profil-etages').value!=='uniforme';
  for(const k of dimensionsMoE){
    $(k).closest('label').hidden=individuel;
    $(k).disabled=individuel||c.mode!=='nouveau'||(k==='largeurs_partages'&&!c.partage);
    for(const el of document.querySelectorAll('[data-profil="'+k+'"]'))el.closest('label').hidden=k==='largeurs_partages'&&!c.partage;
  }
  $('ouvrir-profils').disabled=$('profil-etages').disabled&&!individuel;
  texteSiChange($('aide-largeurs'),(individuel?'Largeurs réglées dans les fiches par étage. ':'')+'Zéro garde les dimensions automatiques · '+n(3*d)+' par spécialiste et '+n(2*d)+' pour le partagé. '+(c.partage?'Le partagé traite chaque token, en plus du Top-K.':'Expert partagé désactivé dans Performance.'));

  texteSiChange($('repartition-etages'),profils.map(({couches,experts,top_k},i)=>
    'E'+i+' · '+couches+'L/'+(experts?experts+'E · K'+top_k+' · largeur '+n(profils[i].h)+(c.partage?' / partagé '+n(profils[i].q):''):'dense')).join(' → '));
  const projection=c.vision||((c.mode!=='nouveau')&&b?.config.vision)?768*d+d*d+2*d:0;
  const params=total+projection;
  const distant=c.workers.trim().length>0;
  const estimations=c.paliers?c.paliers.map(x=>x.mem):cycle?profils.map((_,i)=>memoireEntrainement({...c,etage_actif:i},profils,params,projection)):
    [memoireEntrainement(c,profils,params,projection)];
  const memoire={...estimations.reduce((a,b)=>a.vram>=b.vram?a:b)};
  if(c.paliers)memoire.residentCpu=Math.max(...estimations.map(m=>m.residentCpu+m.relaisRam))-memoire.relaisRam;
  if(c.experience)memoire.residentCpu+=(1832*16+128)*1025*4;
  jury.simuler(c,memoire,params);
  efficacite.simuler(c,memoire,params,profils);
  const groupes=groupesGradient(c,c.etages);
  const placement=memoire.placement, rejoue=placement?.mode==='pagine';
  $('placement-int4').hidden=!placement;
  texteSiChange($('cadence-disque'),rejoue?'Global paginé · les pages de travail sont réécrites à chaque pas. Le checkpoint devient utilisable en fin de paquet.':'Sur disque, chaque paquet écrit tous les étages. Un paquet plus long réduit les écritures et retarde l’arrêt.');
  if(placement){
    const trajet=groupes[0].map(i=>'E'+i);
    texteSiChange($('placement-prevision'),(rejoue?'Global paginé':'Global résident')+' prévu · '+placement.raison+'. Pics estimés · résident '+gio(placement.resident)+' · paginé '+gio(placement.pagine)+'. Le moteur vérifie à nouveau au lancement.');
    htmlSiChange($('placement-trajet'),'<b>Aller</b> · '+trajet.join(' → ')+'<br><b>Retour</b> · '+trajet.reverse().join(' → ')+
      '<p>'+(rejoue?'Un étage en mémoire de calcul · '+n(c.etages-1)+' recalculs par lot · '+gio(memoire.relaisRam)+' de relais en RAM.':'Tous les étages restent disponibles ensemble pour le retour.')+'</p>');
  }
  for(const opt of $('profondeur').options)opt.hidden=+opt.value>=2&&+opt.value>=c.etages&&!opt.selected;
  const hybride=c.profondeur>1&&c.profondeur<c.etages;
  $('rotation').disabled=!hybride;
  $('auxiliaire').disabled=c.profondeur===1;
  $('gradient-protocole').hidden=!c.experience;
  texteSiChange($('gradient-note'),!c.experience?'':'Données figées sur disque. Quitte le protocole pour modifier les données.');
  htmlSiChange($('schema-gradient'),('<strong>'+(c.profondeur===1?'Local':hybride?'Hybride':'Global')+'</strong> ')+dessinerGradient(groupes)+(hybride&&c.rotation?'<br>Paquet suivant '+dessinerGradient(groupesGradient(c,c.etages,1)):'')+'<p>'+(c.profondeur===1?'Chaque étage corrige sa propre prédiction. La correction s’arrête à sa frontière.':rejoue?'Chaque flèche transmet le gradient complet, même après déchargement des poids.':'Les flèches montrent le trajet de la correction. Les étages d’un même groupe gardent leurs calculs en mémoire ensemble. Un groupe plus grand peut aider les premiers étages à préparer la prédiction finale.')+'</p><small>Pic simulé du modèle · '+gio(memoire.vram)+' · estimation prudente, à confirmer en télémétrie.</small>');
  const {vram,relaisRam}=memoire;
  mouvementStudio(c,profils,memoire,params);
  const taillePoids=memoire.poidsCheckpoint;
  const fichier=taillePoids+memoire.optimiseurCheckpoint;
  const temporaire=rejoue?placement.maxBloc:0;
  const pagine=c.stockage!=='standard';
  texteSiChange($('avance-modele').querySelector('summary'),pagine?'Options avancées · '+(c.precision_experts||'int4').toUpperCase()+' en '+(c.stockage==='ram'?'RAM':'stockage disque')+(c.reprise_pages?' · reprise':''):'Options avancées · stockage, experts et contexte');
  const meilleur=pagine?0:taillePoids;
  const besoinDisque=(!c.couture&&c.reprise_pages&&pagine&&!c.paliers&&!c.construction_int4&&!c.atelier_corpus?1:2)*fichier+meilleur+temporaire;
  const remplissage=estimerRemplissage(c,cycle);
  const tokensParPas=c.paliers?c.paliers.reduce((s,x)=>s+x.b*x.t*c.parcours_int4.tours,0)/c.pas:c.batch*(corpusSft?corpusSft.tokens/corpusSft.fenetres:c.contexte*remplissage);
  const tokensParPhase=Math.round(tokensParPas*c.pas);
  const tokens=tokensParPhase*(cycle?c.etages:1);
  $('recits-plan').hidden=!recitsActifs;
  $('donnees-libres').hidden=!!dossierChoisi||recitsActifs;
  $('part-recits').disabled=!!(recitsActifs&&b?.recette?.recits!=null);
  if(dossierChoisi||estSft(c))$('corpus-plan').hidden=true;
  else atelierCorpus.afficher(c,tokensParPhase);
  const gpu=c.device==='cpu'?null:telemetrie?.ressources?.gpu?.find(g=>g.index===Number(c.device.split(':')[1]||0));
  const disque=pagine&&c.volume_pages==='maison'?espacesPages.maison?.libre:telemetrie?.ressources?.disque?.libre;
  jauges(c,memoire,gpu,disque,besoinDisque);
  const ratioChinchilla=TOKENS_PAR_PARAMETRE;
  const cibleChinchilla=params*ratioChinchilla;
  const repriseChinchilla=c.mode==='resume'&&b&&b.type!=='Fine-tuné'&&!cycleSft&&!projection;
  const voirChinchilla=((c.mode==='nouveau'||c.mode==='greffe')&&!projection)||repriseChinchilla;
  let reperes=voirChinchilla ? [
    ['Budget actuel par paramètre',n(tokens/params)+' tokens · repère ≈'+ratioChinchilla],
    ['Tokens au repère pour cette taille',n(cibleChinchilla)],
    ['Pas au repère Chinchilla',n(Math.ceil(cibleChinchilla/tokensParPas))],
    ['Taille au repère avec ce budget','≈ '+n(tokens/ratioChinchilla/1e6)+' M paramètres']
  ] : [];
  if(repriseChinchilla){
    const suivi=mesuresChinchillaReprise(b);
    const vus=suivi?.historique?.at(-1)?.tokens;
    const cible=suivi?.cible??cibleChinchilla;
    const pct=t=>new Intl.NumberFormat('fr-FR',{style:'percent',maximumFractionDigits:4}).format(t/cible);
    const minimum=vus?.length?Math.min(...vus):null;
    const projection=vus?.length?Math.min(...vus.map((t,i)=>
      t+(cycle||c.etage_actif<0||c.etage_actif===i?tokensParPhase:0))):null;
    reperes=[
      ['Repère Chinchilla',n(cible)+' tokens par étage'],
      ['Progression actuelle',minimum==null?'Historique indisponible ou en cours de chargement':
        pct(minimum)+' · '+n(minimum)+' tokens à l’étage le moins exposé'],
      ['Après ce palier · estimation',projection==null?'—':pct(projection)+' · '+n(projection)+' tokens au minimum'],
      ['Tokens manquants au repère',minimum==null?'—':n(Math.max(0,cible-minimum))],
      ['Pas supplémentaires au repère',minimum==null?'—':cycle||c.etage_actif<0
        ?n(Math.ceil(Math.max(0,cible-minimum)/tokensParPas))+(cycle?' par étage si le débit en tokens par pas se maintient':'')
        :'Dépend des prochains étages entraînés']
    ];
  }
  const comparaison=comparaisonPretrain(c,actifs);
  const debit=debitPrevisionnel(comparaison?.reference);
  const inconnuPages=pagine&&!(+$('reference').value>0);
  if(pagine){
    const cible=+$('minutes-guide').value;
    const phrase=cible?'Pour terminer en '+n(cible)+' minutes, il faut tenir '+n(tokens/(60*cible))+' tokens/s.':'Fixe un budget en minutes dans le comparateur du modèle pour connaître le débit nécessaire.';
    const decoupe=pas=>{
      const joint=c.construction_int4?.joint;
      const fin=joint===-1?pasConsolidation(pas):Math.min(pas,joint||0);
      return Math.ceil((pas-fin)/Math.max(1,c.refresh))+Math.ceil(fin/Math.max(1,c.refresh));
    };
    const paquets=c.paliers?c.paliers.reduce((s,x)=>s+x.paquets,0):decoupe(c.pas);
    const ram=c.stockage==='ram', intervalle=60*Math.max(1,c.sauvegarde_minutes||5);
    const secondesPaquet=Math.max(1,c.refresh)*tokensParPas/debit.min;
    const parCopie=Math.max(1,Math.ceil(intervalle/secondesPaquet));
    const minimum=c.paliers?.length||1,copies=ram?Math.max(minimum,Math.ceil(paquets/parCopie)):paquets;
    const prevision=ram&&inconnuPages&&paquets>1
      ? 'Entre '+n(minimum)+' et '+n(paquets)+' sauvegardes possibles, soit '+gio(minimum*fichier)+' à '+gio(paquets*fichier)+'. La borne haute suppose une sauvegarde à chaque paquet.'
      : 'Environ '+n(copies)+' sauvegarde'+(copies===1?'':'s')+' · '+gio(copies*fichier)+' écrits en tout.';
    const cadence=ram?'Intervalle demandé · '+n(c.sauvegarde_minutes)+' min. La sauvegarde finale est comprise.':'Une sauvegarde par paquet.';
    const estimation=rejoue&&!ram?
      n(paquets)+' checkpoints prévus · environ '+gio(placement.octetsEtages*c.pas+paquets*(fichier-placement.octetsEtages))+' écrits au total, pages de travail comprises. Le dernier checkpoint validé reste disponible pendant les écritures.':
      prevision+' '+cadence;
    texteSiChange($('estimation-copies'),estimation);
    htmlSiChange($('faisabilite-pages'),'<b>Ce que coûtera le stockage</b><p>'+estimation+' Les deux générations occupent environ '+gio(2*fichier+temporaire)+' avec les fichiers temporaires.</p><p>'+phrase+' '+(inconnuPages?'Relève le débit après le deuxième paquet, puis renseigne-le dans les hypothèses du simulateur.':'Avec le débit saisi, tu peux traiter environ '+n(debit.min*86400)+' tokens par jour.')+'</p>');
  }
  $('estimation-copies').hidden=!pagine;
  const mesureRequise=!!c.efficacite&&!(+$('reference').value>0);
  const duree=mesureRequise?'Débit à mesurer avec ces options':inconnuPages?'Débit paginé à mesurer':fourchette(tokens/debit.max,tokens/debit.min,dureePrevisionnelle);
  const autreDuree=comparaison&&!pagine&&!mesureRequise ? [[comparaison.nom+' · à budget égal',
    fourchette(tokens/debit.max*comparaison.autre,tokens/debit.min*comparaison.autre,dureePrevisionnelle)
    +' · projection']] : [];
  const baseDebit=mesureRequise?'Saisis le débit global mesuré avec ces réglages':inconnuPages?'Saisis un débit mesuré avec le même stockage':fourchette(debit.min,debit.max,n)+' tok/s · '+debit.origine;
  const prix=c.cout_h&&!inconnuPages&&!mesureRequise
    ? fourchette(c.cout_h*tokens/debit.max/3600,c.cout_h*tokens/debit.min/3600,n)+' $' : '—';
  const detailVram=c.device==='cpu'?null:[
    memoire.paire&&memoire.vram===memoire.paire?'Pic estimé pendant la consolidation':'Pic estimé · étage '+memoire.i,
    'Poids '+gio(memoire.poids),
    'Optimiseur '+gio(memoire.optimiseur),
    'Activations et transitoires de l’étage '+gio(memoire.etage),
    'Dont projection du vocabulaire par tranches '+gio(memoire.logitsTranche),
    c.paliers?'Inclut les fenêtres, les résumés et une provision pour les scores d’attention.':'Hypothèse SDPA fusionnée. Si les scores d’attention sont matérialisés en FP32, prévoir jusqu’à environ '+gio(memoire.surcoutAttention)+' de plus dans cette estimation.'
  ].join('\n');
  const detailRelais='Activations détachées conservées en RAM système pour le paquet en cours. Cela s’applique aussi lorsque l’offload des poids est désactivé. Les buffers du corpus et les états de l’optimiseur sont exclus.';
  const estimationMoE=[];
  if(pagine&&!c.paliers){
    const dernier=profils.at(-1);
    if(dernier?.experts){
      const intervalle=intervalleCroissance(c.etages)*1e6;
      estimationMoE.push(['Jalons complets sur ce budget',n(Math.floor(tokens/intervalle))+' × '+n(intervalle/1e6)+' M','La télémétrie compare la première validation et celles qui suivent chaque jalon. Pour affiner la cadence, ajuste le conseil dans Télémétrie.'],
        ['Sélections par expert · dernière couche',n(Math.round(tokens*dernier.top_k/dernier.experts)),'Moyenne théorique sur cette phase si le routage est équilibré. Un expert gelé lit les tokens sans mise à jour.']);
      if(compatible3060(c)&&c.etages<7){
        const p=presets.moe_3060_7b;
        estimationMoE.push(['Après un ajout identique',tailleModele({params:parametresTexte({...p,vocab:c.vocab,etages:c.etages+1,layers:p.layers*(c.etages+1)}).total}),'Prépare l’ajout pour recalculer la mémoire et le coût avant de lancer.']);
      }
    }
  }
  const stats=[['Paramètres totaux',n(params)],...estimationMoE,...efficacite.lignes(c),['Actifs / token texte',n(actifs)],c.device==='cpu'?['RAM · CPU',gio(ramProjet(c,memoire))]:['VRAM estimée',gio(vram),detailVram],
    ...(placement?[['Global résident · pic estimé',gio(placement.resident)],['Global paginé · pic estimé',gio(placement.pagine)],['Placement prévu',rejoue?'Paginé':'Résident']]:[]),
    ...(c.stockage==='ram'?[['RAM de travail',gio(memoire.residentCpu+relaisRam)],['RAM avec copie de sécurité',gio(memoire.residentCpu+relaisRam+fichier),'La copie supplémentaire permet au calcul de continuer pendant l’écriture.']]:[]),
    ['Relais inter-étages · RAM système',gio(relaisRam),detailRelais],
    ...(c.etage_actif>=0?[["Poids hors étage actif · RAM",gio(memoire.poidsGelesRam)],
                         ["RAM estimée · modèle, optimiseur et relais",gio(memoire.residentCpu+relaisRam)]]:[]),
    [pagine?'Génération paginée':'Checkpoint avec.pt',gio(fichier)],...(pagine?[]:[['Réserve meilleur.pt',gio(meilleur)]]),['Pic disque avec écriture',gio(2*fichier+meilleur+temporaire)],
    ['LR recommandé',conseilLR],...estimationLR,
    ...(c.mode==='resume'&&!cycle&&c.etage_actif<0&&c.lr_auto&&b?.recette?.lr_effectif>0
      ? [['LR maximal au premier pas',lrScientifique(Math.min(c.lr,b.recette.lr_effectif)),
          'Le LR automatique ne dépasse pas le dernier LR de l’optimiseur repris.']]:[]),
    ['Budget tokens',cycleSft&&!corpusSft?'Calculé après analyse du corpus':
      cycle?n(tokensParPhase)+' vus par étage · '+n(c.cycle_memes_lots||cycleSft?tokensParPhase:tokens)+' lus sur le cycle':n(tokens),corpusSft?'Calculé à partir de la longueur moyenne des fenêtres encodables du corpus analysé.':null],...reperes,['Temps estimé',cycleSft&&!corpusSft?'En attente de l’analyse':duree],['Base de l’estimation',baseDebit],...autreDuree,['Coût actif indicatif',prix]];
  $('chinchilla-note').hidden=!voirChinchilla;
  htmlSiChange($('estimate-stats'),stats.map(([label,valeur,detail])=>{
    const info=detail?' tabindex="0" title="'+esc(detail)+'" aria-label="'+esc(valeur+' · '+detail)+'"':'';
    return '<div><dt>'+esc(label)+'</dt><dd'+info+'>'+esc(valeur)+'</dd></div>';
  }).join(''));
  const ratio=gpu?vram/gpu.libre:0;
  $('vram-meter').parentElement.hidden=$('vram-label').hidden=c.device==='cpu';
  $('vram-meter').style.width=(c.device==='cpu'?0:Math.min(100,ratio*100))+'%';
  $('vram-meter').classList.toggle('limite',ratio>.85);
  texteSiChange($('vram-label'),gpu?gpu.nom+' · '+gio(gpu.libre)+' libres / '+gio(gpu.total):'VRAM détectée indisponible pour ce périphérique.');
  const alertes=[];
  const problemeEff=efficacite.erreur(c);
  if(problemeEff)alertes.push(problemeEff);
  afficherCorrectionsPages(c);
  afficherConstruction(c,estimations,gpu,profils);
  expliquerAutomatismes(c,cycle,estimations,gpu);
  if(pagine){
    if(rejoue&&c.stockage==='ram'&&telemetrie?.ressources?.ram?.libre!=null&&memoire.residentCpu+relaisRam>telemetrie.ressources.ram.libre*.82)
      alertes.push('Si le moteur bascule sur disque, les pages seront réécrites à chaque pas. Vérifie la RAM avant le lancement.');
    if(rejoue&&c.stockage==='disque')alertes.push('Pages de travail sur disque · environ '+gio(c.pas*placement.octetsEtages)+' écrits sur le run. Un paquet plus long ne réduit pas les mises à jour des étages. Privilégie le stockage en RAM si possible.');
    else if(c.stockage==='disque'&&!c.paliers&&!c.construction_int4&&c.pas/c.refresh>1)alertes.push('Écritures estimées sur le run · '+gio(Math.ceil(c.pas/c.refresh)*fichier)+'. Augmenter la taille du paquet réduit les écritures et espace les sauvegardes.');
  }
  const sft=c.mode==='finetune'||recommandation?.strategie==='SFT'||(c.mode==='resume'&&b?.type==='Fine-tuné');
  afficherProfil(c,b,total,actifs,tokens,sft);
  if(sft&&!c.vision){
    texteSiChange($('profil-resume'),corpusSft?.exemples!=null?'SFT · réponses supervisées':corpusSft?'Adaptation sur texte brut':'SFT · format à vérifier');
    texteSiChange($('profil-lecture'),'Compare la validation et les réponses sur des questions inédites. Vérifie les relances avec et sans historique.');
  }
  if($('profils-tous').dataset.sft!==String(sft)){
    $('profils-tous').dataset.sft=String(sft);
    filtrerPresets();
  }
  if(!c.lr_auto&&sft&&c.lr>5e-5)
    alertes.push('LR trop élevé pour un fine-tuning. La validation BPB risque de remonter.');
  if(!c.couture&&!c.lr_auto&&!sft&&c.lr>0&&c.lr<5e-5)
    alertes.push('LR très bas pour un pré-entraînement. La convergence risque de ralentir.');
  if(disque!=null&&besoinDisque>disque*(pagine ? .90 : 1))alertes.push('Espace disque critique. Libère de la place avant le lancement pour préserver l’écriture atomique.');
  if(pagine&&gpu){
    const budget=gpu.libre*.90,manque=Math.ceil((vram-budget)/2**20);
    const conseil=placement&&!rejoue&&placement.pagine<=budget?'Choisis Global paginé dans Budget.':c.paliers?'Réduis le segment ou les fenêtres dans Modèle, puis vérifie la ligne du palier concerné.':manque<=c.cache_mio?'Réduis le cache GPU à '+(c.cache_mio-manque)+' Mio maximum.':c.batch>1?'Réduis la taille du batch dans Performance.':!c.checkpointing?'Active Gradient checkpointing dans Performance.':c.tranche>1?'Réduis les experts par tranche dans Architecture.':'Libère de la VRAM ou réduis le contexte.';
    texteSiChange($('vram-label'),gpu.nom+' · '+gio(gpu.libre)+' libres · budget après marge de 10 % · '+gio(budget));
    if(c.construction_int4?.joint>0&&estimations.some(x=>x.paire>.85*gpu.libre))alertes.push('Consolidation manuelle au-dessus de 85 % de la VRAM libre. Réduis le batch ou choisis Gel strict.');
    if(manque>0)alertes.push('E'+memoire.i+' dépasse le budget de '+n(manque)+' Mio. '+conseil);
    else if(ratio>.8)alertes.push(langageModele(
      'Marge de démarrage estimée · '+gio(budget-vram)+' = 90 % de la VRAM libre maintenant ('+gio(budget)+') moins le pic prévu ('+gio(vram)+'). Le calcul réserve tout le cache et des temporaires qui ne culminent pas toujours ensemble. Un entraînement en cours réduit déjà la mémoire libre.',
      'Estimated startup headroom · '+gio(budget-vram)+' = 90% of currently free VRAM ('+gio(budget)+') minus predicted peak ('+gio(vram)+'). This budgets the full cache and temporary buffers that may peak at different times. A running job already reduces free memory.').replaceAll('Gio',langageModele('Gio','GiB')));
  }else if(c.device!=='cpu'&&gpu&&ratio>.85)alertes.push('VRAM limite. Réduis le batch ou le contexte, ou active l’offload.');
  for(const w of telemetrie?.workers||[]) if(w.vram_libre!=null&&distant&&memoire.vramEtages[w.etage]>w.vram_libre*.85)
    alertes.push('Marge faible sur le worker '+w.etage+' · '+gio(w.vram_libre)+' libres pour une estimation de '+gio(memoire.vramEtages[w.etage])+'.');
  const ramLibre=telemetrie?.ressources?.ram?.libre;
  if ($('gp-capacite-machine') && telemetrie?.ressources) {
    const besoinRam = ramProjet(c,memoire);
    const carte = c.device === 'cpu' ? 'CPU' : (gpu?.nom || 'GPU non détecté');
    const manque = [];
    if (besoinDisque > (disque ?? Infinity) * (pagine ? .9 : 1)) manque.push('disque');
    if (besoinRam > (ramLibre ?? Infinity) * .8) manque.push('RAM');
    if (gpu && vram > gpu.libre * (pagine ? .9 : .85)) manque.push('VRAM');
    const calcul = c.device === 'cpu' ? 'CPU' : 'VRAM · ' + gio(vram) + ' estimés sur ' + gio(gpu?.libre) + ' libres';
    const carteReference=(telemetrie.ressources.gpu||[]).reduce((a,b)=>!a||b.libre>a.libre?b:a,null);
    const repere=carteReference?repereMachine(carteReference,ramLibre,telemetrie.ressources.disque?.libre):trMateriel('Sur CPU, commence avec un petit modèle et mesure le temps par pas.','On CPU, start with a small model and measure time per step.');
    texteSiChange($('gp-cap-taille'),repere);
    const bilan = 'Modèle de l’atelier · '+tailleModele({params})+' de paramètres · ' + carte + ' · disque ' + gio(besoinDisque) + ' estimés sur ' +
      gio(disque) + ' libres · RAM ' + gio(besoinRam) + ' estimés sur ' + gio(ramLibre) + ' libres · ' + calcul;
    $('gp-capacite-machine').hidden = false;
    texteSiChange($('gp-cap-materiel'), bilan);
    texteSiChange($('gp-capacite-panneau'), repere+' · '+bilan);
    texteSiChange($('gp-cap-confort'), (manque.length ? 'Marge insuffisante en ' + manque.join(', ') + '. ' : '') +
      'Le disque conserve les sauvegardes. Le calcul dépend aussi du batch et du contexte. Vérifie le débit réel en télémétrie après quelques pas.');
  }
  if(c.stockage==='ram'&&ramLibre!=null&&memoire.residentCpu+relaisRam<=ramLibre*.82&&memoire.residentCpu+relaisRam+fichier+2**30>ramLibre)
    alertes.push('La copie supplémentaire risque de manquer de RAM. Le calcul pourra attendre la fin de la sauvegarde.');
  if(ramLibre!=null&&((!pagine&&c.device==='cpu'&&ramLibre<16*params)||ramProjet(c,memoire)>ramLibre*.8))
    alertes.push('Marge RAM faible. Réduis le batch ou la taille des paquets.');
  if(c.etage_actif>=0&&(distant||c.offload||projection||c.geler_llm))alertes.push('Le mode séquentiel nécessite un modèle texte local et les options Offload et Workers désactivées.');
  if(c.cycle_memes_lots&&(!c.hf_dataset||!c.streaming))
    alertes.push('Pour rejouer les mêmes lots, choisis Hugging Face et active Streaming.');
  if(cycleSft&&(c.hf_dataset||c.streaming||(!c.data&&!c.train_file)))
    alertes.push('Le cycle SFT calcule ses pas sur un dossier train/validation ou des fichiers locaux.');
  if(cycleSft&&(distant||c.offload||projection||c.extension))
    alertes.push('Le cycle SFT nécessite un modèle texte local, sans workers, offload ni extension de contexte.');
  if(c.adam8bit&&c.offload&&!distant)alertes.push('AdamW 8 bits et offload local sont incompatibles.');
  if(c.compile&&c.device==='cpu'&&!distant)alertes.push('Compilation désactivée sur CPU. Le calcul utilise le mode eager.');
  if(c.geler_llm&&!projection)alertes.push('Le gel du LLM nécessite un modèle vision.');
  if(c.mode==='greffe'&&(c.etages<2||c.etage_actif>1))
    alertes.push('La greffe nécessite au moins deux étages. Choisis l’étage 0, l’étage 1 ou le mode standard.');
  if(c.mode==='greffe'&&(b?.config.vision||c.vision||c.geler_llm))
    alertes.push('La greffe d’étage 0 est réservée aux checkpoints texte.');
  if(c.mode==='greffe'&&b&&c.contexte<b.config.contexte)
    alertes.push('La greffe conserve au minimum la fenêtre de contexte du checkpoint source.');
  if(c.mode==='ajouter_etage'&&b&&(b.config.vision||b.checkpoint==='manifest.json'||b.config.etages>=32))
    alertes.push('L’ajout nécessite un checkpoint texte monolithique de moins de 32 étages.');
  const preset=presets[presetActif];
  if(c.mode!=='nouveau'&&!b)alertes.push(preset?.base_preset?
    'Sélectionne un checkpoint compatible avec le profil SFT.':'Sélectionne un checkpoint de base.');
  if(c.mode==='finetune'&&b&&preset?.base_preset&&!memeArchitecture(b.config,presets[preset.base_preset]))
    alertes.push('La base sélectionnée modifie l’architecture prévue par le profil SFT.');
  if(c.mode==='nouveau'&&preset?.workers_requis&&c.etage_actif<0&&c.workers.split(',').filter(x=>x.trim()).length!==c.etages-1)
    alertes.push('Pour distribuer ce modèle, renseigne '+(c.etages-1)+' URLs de workers.');
  if(c.mode==='finetune'&&preset?.base_preset&&$('source').value==='data'&&!c.data)
    alertes.push('Prépare le corpus SFT FR + Code ou indique un dossier train/validation.');
  if(c.extension && !['finetune','resume'].includes(c.mode)) alertes.push('L’extension RoPE nécessite une reprise ou un fine-tuning.');
  if(a.kv_heads&&h%a.kv_heads)alertes.push('Le nombre de têtes KV doit diviser '+h+'.');
  if(c.extension&&c.mode==='resume'&&c.hf_dataset)alertes.push('Le changement de contexte recrée les fenêtres Hugging Face et peut relire les premiers documents.');
  if((a.cpu||a.bits)&&!a.distantes?.some(Boolean))alertes.push('Le cache distant reste inactif sans pages distantes.');
  if(c.contexte>=32768&&!c.paliers)alertes.push('Contexte expérimental. Commence par un batch de 1 et vérifie la mémoire, le débit et le rappel sur des textes longs.');
  if(c.kernels.mode!=='standard'&&c.device==='cpu')alertes.push('Kernels CUDA indisponibles sur CPU. Calcul standard.');
  if(c.kernels.mode!=='standard'&&c.compile)alertes.push('Les kernels personnalisés ont priorité sur torch.compile.');
  if(distant&&(c.kernels.mode!=='standard'||Object.keys(a).length||c.moteur!=='adamw'||c.liberer))alertes.push('Les options expérimentales nécessitent des étages locaux.');
  if(c.moteur.includes('hybride')&&!c.experts)alertes.push('Sans experts, le moteur hybride utilise uniquement AdamW.');
  if(c.prefixe_bits&&!cycle&&c.etage_actif<=0)alertes.push('Aucun préfixe gelé à compresser dans ce mode.');
  if(c.layers>128||profils.some(p=>p.couches<1||p.experts<0||p.experts>128||p.top_k<1||p.experts&&p.top_k>p.experts))
    alertes.push('Vérifie les couches et les experts de chaque étage ainsi que le Top-K de chaque étage.');
  assistantGuide?.actualiser(c,b,{params,actifs,vram,tokens,duree,alertes});
  const pointDepart=espacesPages[c.volume_pages]?.reprises[c.reprise_pages];
  const suiviBase=pointDepart?.croissance;
  const croissance=suiviBase?.series?.[intervalleCroissance(suiviBase.etages)]&&suiviBase.dernier?
    {gains:avisCroissance(suiviBase).gains,patience:+$('croissance-patience').value,marge:+$('croissance-marge').value}:null;
  const avis={cartes:telemetrie?.ressources?.gpu,mode:form.elements.mode.value,objectifs,gpu,memoire,croissance,ram:telemetrie?.ressources?.ram?.libre,
    disque,besoinDisque,corpusSft,sft,recette:pointDepart?.source?.atelier_corpus,
    aux:telemetrie?.ressources?.gpu?.find(g=>'cuda:'+g.index===cibleAux(c.device))?.nom};
  if(pagePlan===1)afficherConstructionUI(c,params,avis);
  afficherPlan({c,b,profils,placement,params,actifs,tokens,tokensParPhase,cycle,cycleSft,corpusSft,sft,duree,prix,vram,alertes});
  if(pagePlan===2||pagePlan===3)afficherAtelier(pagePlan,c,avis);
  if(pagePlan===0||pagePlan===4){
    const aide=$(pagePlan===0?'aide-intentions':'aide-lancement');
    aide.hidden=!modeleSimple();
    if(!aide.hidden)htmlSiChange(aide,comparerDecision(pagePlan,pagePlan===0?'objectifs':'final',c,avis));
  }
  htmlSiChange($('warnings'),alertes.map(t=>'<li>'+esc(t)+'</li>').join(''));
}
$('calibrer-lr').onclick=()=>{
  $('lr-auto').checked=true;
  if(suiviLR.erreur)suiviLR.cle=null;
  estimer();
};
form.addEventListener('input',event=>{
  if(form.elements.mode.disabled) return;
  if(event.target.name==='lr')$('lr-auto').checked=false;
  if(['mode','base','width','batch'].includes(event.target.name)&&!assistantGuide.verrouille('lr'))$('lr-auto').checked=true;
  if(event.target===form.elements.etages){
    if(form.elements.mode.value==='greffe')appliquerBase();
    else {
      if($('profil-etages').value!=='uniforme')afficherEditeurEtages(config());
      actualiserEtagesActifs();
    }
  }
  estimer();
});
form.elements.mode.onchange=()=>{
  const strategie=form.elements.mode.value;
  if(strategie==='coudre')return preparerCouture($('base').value||$('models').value);
  const page=pageActive($('base').value)||(strategie==='ajouter_etage'&&!$('base').value?pageActive():null);
  if(page&&['ajouter_etage','resume'].includes(strategie)){
    if($('reprise-pages').value===page.nom&&$('volume-pages').value===page.volume&&$('stockage').value!=='standard'){
      if(strategie==='ajouter_etage')$('ajouter-int4').click();
      else{
        $('profondeur').value='-1';
        appliquerBase();$('etage-actif').value='-1';estimer();
      }
    }else preparerInt4(page,strategie==='ajouter_etage');
    return;
  }
  quitterPages();filtrerBases();
  if(form.elements.mode.value==='finetune'&&!dossierChoisi)regler(sourceSftVide());
  $('lr-auto').checked=true;
  if(['greffe','ajouter_etage'].includes(form.elements.mode.value)&&!form.elements.base.value){
    const actif=catalog.find(m=>m.id===$('models').value);
    if(actif&&!actif.config.vision)form.elements.base.value=actif.id;
  }
  const b=catalog.find(m=>m.id===form.elements.base.value);
  if(form.elements.mode.value==='resume'&&b){reprendreRecette(b);return;}
  appliquerBase();
  if(form.elements.mode.value==='greffe'&&Number(form.elements.etages.value)>1)$('etage-actif').value=1;
  estimer();
};
$('etage-actif').onchange=()=>{
  const choix=$('etage-actif').value;
  if(choix==='cycle-sft'){
    const base=catalog.find(m=>m.id===form.elements.base.value);
    if(form.elements.mode.value==='resume'&&base?.cycle_rejeu?.sft){
      regler({...base.cycle_rejeu.reglages,pas:base.cycle_rejeu.pas,etage_actif:'cycle-sft'});
      return;
    }
  }
  if(choix==='cycle'||choix==='cycle-rejeu'){
    const base=catalog.find(m=>m.id===form.elements.base.value);
    if(choix==='cycle-rejeu'&&base?.cycle_rejeu){
      regler({...base.cycle_rejeu.reglages,pas:base.cycle_rejeu.pas,etage_actif:'cycle-rejeu'});
      return;
    }
    form.elements.pas.value=(choix==='cycle-rejeu'&&base?.cycle_rejeu?.pas)||1000;
  }
  estimer();
};
form.elements.base.onchange=()=>{
  if(form.elements.mode.value==='coudre')return preparerCouture($('base').value);
  const page=pageActive($('base').value);
  if(page&&['resume','ajouter_etage','coudre'].includes(form.elements.mode.value)){
    const ajout=form.elements.mode.value==='ajouter_etage';
    preparerInt4(page,ajout);
    return;
  }
  quitterPages();
  const b=catalog.find(m=>m.id===form.elements.base.value);
  if(form.elements.mode.value==='resume'&&b){reprendreRecette(b);return;}
  $('lr-auto').checked=true;appliquerBase();estimer();
};
form.elements.extension.onchange=()=>{appliquerBase();estimer();};
$('profil-etages').onchange=()=>{afficherEditeurEtages(null);actualiserEtagesActifs();estimer();};
$('source').onchange=()=>{source($('source').value);estimer();};
const orientationsCorpus={
  generaliste:{note:'Active l’atelier multilingue et son filtre adapté. Le mélange commun est remplacé, les recettes propres aux étages sont conservées.'},
  mixte:{
    poids:[.45,.25,0,.10,.05,.15],
    note:'55 % de texte français, 25 % de Python et 20 % de problèmes résolus en anglais, par nombre d’exemples.'
  },
  equilibre:{
    poids:[.40,.25,.20,.15],
    note:'40 % FineWeb-2 FR, 25 % Python, 20 % FineWeb-Edu EN, 15 % Wikipédia FR.'
  },
  python:{
    poids:[.15,.80,0,.05],
    note:'80 % Python, 15 % FineWeb-2 FR, 5 % Wikipédia FR.'
  },
  texte:{
    poids:[.65,0,.20,.15],
    note:'65 % FineWeb-2 FR, 20 % FineWeb-Edu EN, 15 % Wikipédia FR.'
  },
  raisonnement:{
    poids:[.65,0,0,.15,.05,.15],
    note:'80 % de texte français, 5 % de GSM8K et 15 % d’OpenMathInstruct-2. Les poids règlent le mélange des exemples. Les problèmes et leurs solutions sont en anglais.'
  }
};
const sourcesOrientations=[
  'HuggingFaceFW/fineweb-2:fra_Latn:text',
  'codeparrot/github-code-clean:Python-all:code',
  'HuggingFaceFW/fineweb-edu:sample-10BT:text',
  'wikimedia/wikipedia:20231101.fr:text',
  'openai/gsm8k:main:question+answer',
  'nvidia/OpenMathInstruct-2:default:problem+generated_solution'
];
const orientationCorpus=$('orientation-corpus'), appliquerOrientation=$('appliquer-orientation-corpus');
orientationCorpus.onchange=()=>{
  const nom=orientationCorpus.value;
  appliquerOrientation.disabled=!nom;
  appliquerOrientation.textContent=nom==='dialogue'?'Configurer le SFT dialogue':'Appliquer au corpus';
  texteSiChange($('orientation-corpus-info'),nom==='dialogue'
    ? 'Passe en fine-tuning depuis la base sélectionnée et choisit le profil de préparation des échanges courts.'
    : orientationsCorpus[nom]?.note||'Choisis un mélange pour ton corpus, indépendamment du profil d’architecture.');
};
appliquerOrientation.onclick=()=>{
  const nom=orientationCorpus.value, c=config();
  const base=catalog.find(m=>m.id===c.base);
  const info=$('orientation-corpus-info');
  if(c.mode==='resume'&&base?.cycle_rejeu){
    texteSiChange(info,'Le cycle interrompu a un corpus en cache. Termine-le avant de changer son orientation.');
    return;
  }
  if(nom==='dialogue'){
    const id=base?.id||$('models').value;
    if(pageActive(id)){texteSiChange(info,limiteINT4);return;}
    if(!id){texteSiChange(info,'Sélectionne un checkpoint de base pour le fine-tuning.');return;}
    regler({mode:'finetune',base:id,extension:false,lr_auto:true,
      ...(c.cycle_etages?{etage_actif:'cycle-sft'}:{})});
    $('corpus-sft-profil').value='fr-texte';
    $('corpus-sft-profil').onchange();
    texteSiChange(info,'Fine-tuning sélectionné. Choisis un corpus conversationnel local ou prépare le profil Dialogue FR · sans code ci-dessous.');
    return;
  }
  const profil=orientationsCorpus[nom];
  if(!profil)return;
  if(c.mode==='finetune'||c.mode==='resume'&&base?.type==='Fine-tuné'){
    texteSiChange(info,'Ce mélange brut se règle en pré-entraînement. Pour une phase SFT, choisis un corpus conversationnel.');
    return;
  }
  if(nom==='generaliste'){
    regler({hf_dataset:recetteGeneraliste,hf_config:'',hf_split:'train',hf_rows:0,text_field:'text',streaming:true,
      atelier_corpus:{...presets.moe_3060_7b.atelier_corpus,etages:c.atelier_corpus?.etages||{}}});
    texteSiChange(info,profil.note);
    return;
  }
  const spec=profil.poids.flatMap((p,i)=>p?[sourcesOrientations[i]+'='+p.toFixed(2)]:[]).join(',\n');
  regler({hf_dataset:spec,hf_config:'',hf_split:'train',hf_rows:0,text_field:'text',streaming:true});
  texteSiChange(info,profil.note+(c.mode==='resume'?' Si le mélange change, Syncro ouvre le nouveau flux depuis le début et reprend les poids du checkpoint.':''));
};
$('fill').oninput=$('reference').oninput=estimer;
$('pas-sft-passage').onchange=estimer;
$('pas-sft-manuel').oninput=estimer;
const cataloguePresets = {
  syncro160_pre:['Pré-entraînement · compact','Syncro-160M-FR · Français + Python (3,2B tokens)',
    'Pré-entraînement léger sur 70 % de textes français et 30 % de fichiers Python.',
    'Environ 160 M de paramètres totaux et 67 M actifs par token. Avec 65 105 pas au batch 48, le budget atteint environ 3,2 milliards de tokens à lots pleins. La comparaison de durée au 420M extrapole le nombre de paramètres actifs par token et reste à mesurer.'],
  syncro420_pre:['Pré-entraînement · compact','Syncro-420M-FR · Pré-entraînement (3,2B tokens)',
    'Socle français et code avec un budget de 3,2 milliards de tokens pour explorer la génération de texte et de Python.',
    'Cette architecture compte environ 422 M de paramètres, dont 167 M actifs par token. Le batch 48 vise un GPU de 32 Gio. Le débit sans checkpointing dépend du GPU et du lot. Sur 12 Gio, commence avec un batch de 16 et active le gradient checkpointing. Le budget de 3,2 milliards suppose des lots pleins.'],
  syncro420_sft:['Fine-tuning','Syncro-420M-FR · SFT Polissage Local (RTX 3060)',
    'Passe unique d’alignement conversationnel et Python propre sur la base brute Syncro-420M-FR.',
    'Le mode --finetune repart des poids dans un nouveau dossier et conserve le checkpoint source. Studio sélectionne le dernier corpus SFT FR + Code complet.'],
  fondamental:['Pré-entraînement','Fondamental FR / Code','Corpus pondéré bilingue. Nouveau tokenizer et apprentissage du socle.'],
  sft:['Fine-tuning','SFT conversationnel doux','Repart des poids, avec un taux adapté à la base et un optimiseur neuf.'],
  contexte:['Adaptations','Extension de contexte RoPE','Allonge la fenêtre de la base avec un petit batch.'],
  vision:['Adaptations','Alignement multimodal','Gèle le LLM. Sélectionne une base et un JSONL image/texte.']
};
function baseCompatible(id){
  const cible = presets[id];
  if (!cible) return '';
  const bases = catalog.filter(m=>!m.config.vision && memeArchitecture(m.config,cible));
  const actuelle = form.elements.base.value;
  return bases.find(m=>m.id===actuelle)?.id || bases.find(m=>m.type!=='Fine-tuné')?.id || '';
}

async function chargerProfils(){
  const liste=await api('presets');
  liste.moe_3060_7b={
    ...liste.fil_fr_60m,mode:'nouveau',base:'',stockage:'ram',reprise_pages:'',workers:'',etage_actif:-1,
    layers:5,etages:1,width:1024,experts:64,top_k:2,partage:true,largeurs_experts:[1472],largeurs_partages:[1024],
    contexte:1024,vocab:32768,contexte_direct:true,porte_contexte:false,attention_config:{},
    batch:8,pas:Math.ceil(3e9/(8*1024)),report:250,refresh:10,seed:19,lr_auto:true,checkpointing:false,
    tranche:8,cache_mio:1152,anticiper:true,sauvegarde_minutes:10,prefetch:true,
    kernels:{mode:'auto',ordonnanceur:true},placement_global:'auto',auxiliaire:0,rotation:false,
    collectif:null,controleur_auto:false,hf_dataset:recetteGeneraliste,streaming:true,remplissage:100,
    atelier_corpus:{packing:true,recycler:true,dedup:true,proches:true,pedagogie:'domaine',seuil:40,unite:'tokens',langue:'toutes',etages:{}},
    fiche:['Croissance progressive','RTX 3060 · MoE INT4 · 1 B → 7 B',
      'Départ avec E0 seul · 5 couches, 64 spécialistes dont 2 par token et un expert partagé. 3 milliards de tokens · 30 % français, 20 % anglais, 10 % autres langues, 15 % programmation et 25 % maths, sciences, raisonnement et dialogue. Vocabulaire cible de 32 768. Bilan tous les 250 M. Ajuste les proportions dans Données → Composer par compétence.',
      'Une seule 3060, sans professeur. Experts en RAM, tranches de 8, cache GPU de 1 152 Mio. Après chaque ajout, sélectionne la nouvelle sauvegarde puis prépare la passe globale avec ciblage automatique. Six ajouts donnent 35 couches.']
  };
  // Le profil avec arbitre privilégie les récits français.
  if(liste.fil_fr_60m){
    liste.fil_fr_60m_arbitre={
      ...liste.fil_fr_60m, etages:4, layers:12, batch:16, pas:18311, report:500,
      hf_dataset:recetteNarrative,
      collectif:{k:32,memoire:false}, controleur_auto:false,
      fiche:['Français · complétion','Fil français · 60 M · 4 étages + arbitre',
        'Quatre étages denses de trois couches apprennent sur 300 M de tokens, dont 40 % de récits répartis sur trois sources et 15 % de littérature classique visés. L’arbitre se calibre sur CPU tous les 500 pas et à la fin, sans modifier les étages.',
        'Après le run, compare Tous les étages, Vote pondéré et Arbitre statistique dans le banc d’essai. La mémoire des conclusions et le contrôleur classique sont désactivés pour isoler l’effet du vote.']
    };
  }
  if(liste.fil_fr_60m_arbitre){
    const base=liste.fil_fr_60m_arbitre;
    liste.fil_fr_60m_contextuel={...base,collectif:{...base.collectif,contextuel:true,dimension:32},
      fiche:[base.fiche[0],'Fil français · 60 M · duel des arbitres',base.fiche[2],
        'Deux arbitres sur les mêmes positions. Le statistique dose les avis, le contextuel reclasse aussi les candidats avec une attention de dimension 32. Compare leur précision et leur perte dans Télémétrie.']};
  }
  if(liste.fil_fr_60m_contextuel){
    const base=liste.fil_fr_60m_contextuel;
    liste.fil_fr_60m_continu={...base,collectif:{...base.collectif,continu:true,positions:128},
      fiche:[base.fiche[0],'Fil français · 60 M · arbitres en continu',
      'Les deux arbitres apprennent sur le périphérique du modèle. 128 positions par pas donnent jusqu’à 2 343 808 exemples sur 18 311 pas.',
      'Chaque sauvegarde conserve les poids et les moments AdamW. Le CPU évalue les deux arbitres sur des textes de validation tous les 500 pas et à la fin.']};
  }
  if(liste.fil_fr_60m_continu){
    const base=liste.fil_fr_60m_continu;
    liste.reprise_fil_fr_60m_300m={...base,mode:'resume',seed:19,
      atelier_corpus:{packing:true,recycler:true,unite:'tokens',dedup:true,langue:'toutes',qualite:false,etages:{}},
      fiche:[base.fiche[0],'Fil français · reprise 60 M · +300 M',
        'Reprend le 60 M du pas 18 311 (0788c) avec son optimiseur. Batch 16 × 1 024 × 18 311 pas supplémentaires, soit 300 007 424 tokens. Le nouveau mélange peut relire des textes.',
        'Les quatre étages continuent ensemble. Le vote statistique sert de référence au reclassement contextuel appris en continu. Compare les deux au dernier étage sur les mêmes récits.']};
  }
  return liste;
}
const fichePreset = id => presets[id]?.fiche || cataloguePresets[id];
const choixPreset=$('preset-choix');
function texteRecherche(texte){
  return texte.normalize('NFD').replace(/\p{M}/gu,'').toLowerCase();
}
function actualiserFichePreset(){
  const entree=fichePreset(choixPreset.value);
  $('preset-fiche').hidden=!entree;
  $('preset-appliquer').disabled=!entree;
  if(!entree)return;
  const [,,objectif,note]=entree;
  $('preset-objectif').textContent=objectif;
  $('preset-note').hidden=!note;
  $('preset-note').textContent=note||'';
}
function filtrerPresets(){
  const ancien=choixPreset.value;
  const mots=texteRecherche($('preset-recherche').value).trim().split(/\s+/).filter(Boolean);
  const groupes=new Map();
  const principaux=['moe_3060_7b','fil_fr_60m','syncro1370_pre','fondamental','sft','contexte',new URLSearchParams(location.search).get('profil')];
  for(const id of Object.keys(presets)){
    if(!presets[id].profil_local&&!mots.length&&!$('profils-tous').checked&&($('profils-tous').dataset.sft==='true'
      ?presets[id].mode!=='finetune'&&id!=='sft':!principaux.includes(id)))continue;
    const [categorie,titre,objectif,note]=fichePreset(id);
    const fiche=texteRecherche([id,categorie,titre,objectif,note||''].join(' '));
    if(!mots.every(mot=>fiche.includes(mot)))continue;
    if(!groupes.has(categorie)){
      const groupe=document.createElement('optgroup');
      groupe.label=categorie;
      groupes.set(categorie,groupe);
    }
    groupes.get(categorie).append(new Option(titre,id));
  }
  choixPreset.replaceChildren(new Option(groupes.size?'Choisir un profil':'Aucun profil correspondant',''),...groupes.values());
  if([...choixPreset.options].some(o=>o.value===ancien))choixPreset.value=ancien;
  actualiserFichePreset();
}
$('preset-recherche').oninput=$('profils-tous').onchange=()=>{filtrerPresets();estimer();};
choixPreset.onchange=()=>{actualiserFichePreset();estimer();};
$('preset-appliquer').onclick=async()=>{
  const id=choixPreset.value;
  if(!presets[id])return;
  const cible=presets[id].mode||'nouveau';
  if(modeleSimple()&&pagePlan===1&&(cible!==form.elements.mode.value||presets[id].base&&presets[id].base!==form.elements.base.value||presets[id].base_preset)&&
    !confirm(langageModele('Ce profil peut changer la base ou la stratégie. Continuer avec « ','This profile may change the base or strategy. Continue with “')+strategiesModele()[cible][0]+langageModele(' » ?','”?')))return;
  $('preset-appliquer').disabled=true;
  $('preset-recherche').disabled=choixPreset.disabled=true;
  message('');
  try{
    if('data' in presets[id])presets=await chargerProfils();
    const [,titre,doc,note]=fichePreset(id);
    const valeurs={etage_actif:-1,lr_auto:true,...presets[id]};
    const remplissage=valeurs.remplissage ?? (['syncro420_pre','syncro160_pre'].includes(id)?100:null);
    if(remplissage!==null)$('fill').value=remplissage;
    if(valeurs.profil_local){
      if(!catalog.some(m=>m.id===valeurs.base))throw Error('Checkpoint introuvable dans le catalogue.');
      if(dossierChoisi&&!confirm('Remplacer le corpus actif par les dialogues du profil SFT local ?'))return;
      if(dossierChoisi)conserverDossier('');
      $('sft-auto').checked=true;
      $('pas-sft-passage').value='1';
    }
    if(valeurs.base_preset)valeurs.base=baseCompatible(valeurs.base_preset);
    if(id==='sft'&&estSft(config())&&form.elements.base.value)valeurs.base=form.elements.base.value;
    if(valeurs.etage_actif>=0)valeurs.workers='';
    if(id==='moe_3060_7b'){
      $('long-actif').checked=false;
      for(const k of ['pas','batch'])delete form.elements[k].dataset.origine;
    }
    if(id==='reprise_fil_fr_60m_300m'||valeurs.experience){
      const candidats=catalog.filter(m=>m.nom.endsWith('· 0788c')&&m.pas===18311&&m.params===59735040&&m.tokens_vus===300007424);
      if(candidats.length!==1||!Array.from(form.elements.base.options).some(o=>o.value===candidats[0].id))
        throw Error('Reprise impossible. Le checkpoint 0788c du pas 18 311 doit être présent une seule fois dans le catalogue.');
      valeurs.base=candidats[0].id;
    }
    if(!valeurs.base&&!valeurs.base_preset&&valeurs.mode!=='nouveau'&&!form.elements.base.value)valeurs.base=$('models').value;
    presetActif=id;
    regler(valeurs);
    expliquer(titre,note ? doc+' '+note : doc);
    $('preset-etat').textContent='Dernier profil appliqué · '+titre;
    $('preset-etat').hidden=false;
  }catch(e){message(e);}
  finally{
    $('preset-recherche').disabled=choixPreset.disabled=false;
    actualiserFichePreset();estimer();
  }
};
filtrerPresets();

const nomCourt = m => (m.alias || 'Syncro ' + m.code);
const tailleModele = m => m.params == null ? '—' :
  m.params >= 1e9 ? n(m.params/1e9)+' B' : n(m.params/1e6)+' M';
const typeCourt = m => m.type === 'Fine-tuné' ? 'SFT' : 'Base';
function libelleModele(m, liste){
  if(m.int4)return (m.config.precision_experts||'int4').toUpperCase()+' · '+m.nom+' · '+tailleModele(m);
  const nom = nomCourt(m);
  const doublon = liste.some(a=>a.id!==m.id && nomCourt(a).toLowerCase()===nom.toLowerCase());
  return [nom+(doublon?' ('+m.code+')':''), tailleModele(m), typeCourt(m)].join(' · ');
}
function reperesModele(id, lignes){
  $(id).innerHTML=lignes.map(([k,v])=>'<dt>'+esc(k)+'</dt><dd>'+esc(v)+'</dd>').join('');
}
const libellesRecette={
  batch:'Batch',lr:'Taux d’apprentissage de base',lr_effectif:'Dernier LR appliqué',lr_auto:'LR automatique',pas:'Pas demandés pour la phase',
  objectif:'Objectif du dernier checkpoint',report:'Validation tous les N pas',refresh:'Taille des paquets',
  optimiseur:'Optimiseur utilisé',adam8bit:'AdamW 8 bits demandé',checkpointing:'Gradient checkpointing',offload:'Offload RAM',compile:'torch.compile',
  prefetch:'Préchargement des lots',device:'Périphérique du run',workers:'Workers du run',
  hf_dataset:'Corpus Hugging Face',hf_config:'Configuration HF',hf_split:'Partition HF',hf_rows:'Limite de lignes HF',
  text_field:'Colonne texte',streaming:'Streaming',data:'Dossier train/validation',
  train_file:'Fichier train',val_file:'Fichier validation',seed:'Graine'
};
let modeleFiche = null;
async function accesHF(data) {
  const statut = $('hf-statut');
  $('hf-sauver').disabled = $('hf-oublier').disabled = true;
  $('hf-secret').disabled = true;
  statut.textContent = 'Chargement…';
  try {
    const etat = await api('hf/token', data);
    $('hf-secret').disabled = false;
    if (!data) $('hf-secret').focus();
    $('hf-machine').textContent = etat.distant ? 'Machine distante' : 'Station locale';
    $('hf-oublier').hidden = !etat.enregistre;
    $('hf-sauver').textContent = etat.enregistre ? 'Remplacer' : 'Enregistrer';
    statut.textContent = etat.enregistre ? 'Token enregistré dans Studio · accès non vérifié.'
      : etat.environnement ? 'La variable HF_TOKEN de la machine est active.' : 'Aucun token enregistré dans Studio.';
  } catch (e) {
    if (data) $('hf-secret').disabled = false;
    statut.textContent = e.message === 'Not Found' ? 'Redémarre Studio après la fin du run pour activer cette option.' : e.message;
  } finally {
    $('hf-sauver').disabled = $('hf-oublier').disabled = $('hf-secret').disabled;
  }
}
$('hf-acces').onclick = () => {
  $('hf-dialog').showModal();
  accesHF();
};
$('hf-fermer').onclick = () => $('hf-dialog').close();
$('hf-dialog').onclose = () => $('hf-auth').reset();
$('hf-auth').onsubmit = event => {
  event.preventDefault();
  accesHF({token:$('hf-secret').value.trim()});
  $('hf-auth').reset();
};
$('hf-oublier').onclick = () => {
  $('hf-auth').reset();
  accesHF({supprimer:true});
};

$('modele-fiche').onclick=()=>{
  if(pageActive())return $('int4-dialog').showModal();
  const m=catalog.find(m=>m.id===$('models').value);
  if(!m)return;
  modeleFiche=m.id;
  $('modele-supprimer').hidden=!m.supprimable;
  const parent=catalog.find(a=>a.id===m.origine);
  $('modele-titre').textContent=nomCourt(m);
  $('modele-alias').value=m.alias;
  $('modele-alias').placeholder='Syncro '+m.code;
  $('modele-note').value=m.note;
  $('modele-erreur').hidden=true;
  const date=m.date ? m.date.slice(0,10)+' à '+m.date.slice(11).replaceAll('-',':') : 'Non renseignée';
  reperesModele('modele-reperes', [
    ['Type',m.type], ['Taille',tailleModele(m)], ['Pas',n(m.pas)],
    ['BPB de validation',m.bpb==null?'—':m.bpb.toFixed(3)],
    ['Contexte',n(m.config.contexte)+' tokens'], ['Date du run',date],
    ...(m.greffe_etage0?[['Étage 0 greffé depuis',m.greffe_etage0.checkpoint.split('/').slice(-2).join('/')
      +(m.greffe_etage0.pas==null?'':' · '+n(m.greffe_etage0.pas)+' pas')]]:[]),
    ...(m.extension_etages?[['Étages conservés','E0 à E'+(m.extension_etages.etages-1)+' · '+
      m.extension_etages.checkpoint.split('/').slice(-2).join('/')]]:[]),
    ['Base d’entraînement',parent ? libelleModele(parent,catalog) : m.origine ? 'Hors catalogue' : 'Non renseignée']
  ]);
  const details=[['Code du run',m.code],['Dossier',m.id],['Checkpoint',m.checkpoint]];
  if(m.origine)details.push(['Dossier de la base',m.origine]);
  reperesModele('modele-technique',details);
  const recette=m.recette||{};
  const etage=recette.etage_actif??m.etage_actif;
  const cycle=recette.cycle_sft_passages!=null?'Cycle SFT · mêmes lots':
    recette.cycle_memes_lots?'Cycle automatique · mêmes lots':
    recette.cycle_etages?'Cycle automatique':etage>=0?'Séquentiel · E'+etage:'Standard';
  reperesModele('modele-recette',[
    ['Exécution',cycle],
    ...(recette.cycle_sft_passages!=null?[['Passages SFT',n(recette.cycle_sft_passages)]]:[]),
    ...Object.entries(libellesRecette).filter(([k])=>recette[k]!==undefined&&recette[k]!=='')
      .map(([k,libelle])=>[libelle,typeof recette[k]==='boolean'?(recette[k]?'Oui':'Non'):String(recette[k])])
  ]);
  texteSiChange($('modele-recette-etat'),m.recette_partielle!==false?'Ancien checkpoint · seules les valeurs retrouvées sont affichées.':'Réglages enregistrés avec ce checkpoint.');
  $('modele-recette-details').open=false;
  $('modele-dialog').showModal();
};
$('modele-fermer').onclick=()=>$('modele-dialog').close();
$('modele-reprendre-recette').onclick=()=>{
  const m=catalog.find(r=>r.id===modeleFiche);
  if(!m)return;
  reprendreRecette(m);
  $('modele-dialog').close();
  location.hash='train';allerEtape(1);
};
$('modele-identite').onsubmit=async e=>{
  e.preventDefault();
  const bouton=$('modele-enregistrer');
  bouton.disabled=true;
  $('modele-erreur').hidden=true;
  try{
    await api('modeles/identite',{modele:modeleFiche,alias:$('modele-alias').value,note:$('modele-note').value});
    await chargerModeles();
    $('modele-dialog').close();
  }catch(err){
    $('modele-erreur').textContent=err.message;
    $('modele-erreur').hidden=false;
  }finally{bouton.disabled=false;}
};

$('modele-supprimer').onclick=async()=>{
  const m=catalog.find(r=>r.id===modeleFiche);
  if(!m?.supprimable)return;
  const cible=contexteHote.distant?'sur la machine distante':'sur cette machine';
  const question=document.documentElement.lang==='en'
    ? 'Permanently delete “'+nomCourt(m)+'” '+(contexteHote.distant?'on the remote machine':'on this machine')+'?\n\n'+m.id+
      '\n\nDeleting a run folder also removes its checkpoints, logs and results.'
    : 'Supprimer définitivement « '+nomCourt(m)+' » '+cible+' ?\n\n'+m.id+
      '\n\nPour un dossier de run, ses checkpoints, journaux et résultats seront effacés.';
  if(!confirm(question))return;
  const supprimer=$('modele-supprimer'), enregistrer=$('modele-enregistrer'), ferme=$('modele-fermer');
  supprimer.disabled=enregistrer.disabled=ferme.disabled=true;
  $('modele-erreur').hidden=true;
  try{
    await api('modeles/supprimer',{modele:m.id,confirmation:m.code});
    $('modele-dialog').close();
    await chargerModeles();
    $('chat-reset').click();
    if(location.hash==='#audit'){
      await chargerAudits();
      await choisirAudit($('models').value);
    }
  }catch(e){
    if(!$('modele-dialog').open)message(e);
    else{
      $('modele-erreur').textContent=e.message;
      $('modele-erreur').hidden=false;
    }
  }finally{supprimer.disabled=enregistrer.disabled=ferme.disabled=false;}
};

function actualiserConnexionApi(){
  $('api-tools').disabled=$('api-protocole').value!=='openai';
  const url = location.origin + '/v1';
  $('api-openai-url').textContent=url;
  $('api-ollama-url').textContent=location.origin;
  const modele=catalog.find(m=>m.id===$('models').value);
  $('api-invite').hidden=!!modele;
  $('api-exemple').hidden=!modele;
  if(!modele){
    $('api-exemple').textContent='';
    $('api-copier').disabled=true;
    return;
  }
  $('api-copier').disabled=false;
  const id=modele.api_id;
  const contexte=modele.config.contexte;
  const config={'$schema':'https://opencode.ai/config.json'};
  if($('api-protocole').value==='ollama'){
    config.model='ollama/'+id+':latest';
    config.providers={ollama:{settings:{baseURL:url}}};
  }else{
    config.model='syncro/'+id;
    config.providers={syncro:{
      name:'Syncro Studio',package:'@opencode/ai/providers/openai-compatible',
      settings:{baseURL:url,apiKey:'syncro-local'},
      models:{[id]:{name:nomCourt(modele),capabilities:{tools:$('api-tools').checked,input:['text'],output:['text']},
                    limit:{context:contexte,output:Math.min(contexte,256)}}}
    }};
  }
  $('api-exemple').textContent=JSON.stringify(config,null,2);
}
$('gp-code').addEventListener('click',event=>{
  if(event.ctrlKey||event.metaKey||event.shiftKey||event.altKey)return;
  requestAnimationFrame(()=>{
    if(location.hash!=='#chat')return;
    const target=$('chat-api').hidden?$('api-int4-note'):$('chat-api');
    if(target===$('chat-api')){
      actualiserConnexionApi();
      target.open=true;
    }
    target.scrollIntoView({block:'center'});
  });
});
$('api-protocole').onchange=actualiserConnexionApi;
$('api-tools').onchange=actualiserConnexionApi;
action('api-copier',()=>navigator.clipboard.writeText($('api-exemple').textContent));

let unifie=[], requeteCatalogue=0, derniereSynchro='';
const pageActive=(id=$('models').value)=>unifie.find(m=>m.id===id&&m.int4);
const limiteINT4='Ce checkpoint INT4 permet la reprise et la génération de texte. Export GGUF disponible pour les profils compatibles. SFT paginé disponible en ligne de commande. Les audits et l’export BF16 demandent un modèle standard.';
for(const id of ['kv-dynamique','prediction','placement-auto','etages-dynamiques'])$(id).addEventListener('change',()=>planChat());
function planChat(){
  const m=unifie.find(x=>x.id===$('models').value);
  if(!m){texteSiChange($('chat-plan'),'Choisir un modèle');return;}
  const select=$('chat-device'),auto=$('chat-auto').checked,a=m.config,d=a.width;
  const gpu=telemetrie?.ressources?.gpu||[],mio=2**20;
  const signature=JSON.stringify(gpu.map(g=>[g.index,g.nom]));
  if(select.dataset.liste!==signature){
    const avant=select.value;
    select.dataset.liste=signature;
    select.replaceChildren(new Option('Automatique','auto'),new Option('CPU · mémoire système','cpu'),
      ...gpu.map(g=>new Option('GPU '+g.index+' · '+g.nom,'cuda:'+g.index)));
    if([...select.options].some(o=>o.value===avant))select.value=avant;
  }
  const bf=a.precision_experts==='bf16';
  $('projection-int4').closest('label').hidden=bf;
  $('projection-int4').closest('label').nextElementSibling.hidden=bf;
  $('etages-dynamiques').closest('label').hidden=a.etages<2;
  const profils=profilsEtages(a);
  const tailles=profils.map(p=>(2*d+1)*(p.largeurs_experts||3*d)+d);
  const experts=m.int4?profils.reduce((s,p,i)=>s+p.couches*p.experts*tailles[i],0):0;
  const plusGrand=Math.max(...tailles),poidsExpert=Math.ceil(plusGrand/128)*(bf?256:68);
  const tetes=d>=256&&d%64===0?d/64:4,kv=a.attention_config?.kv_heads||tetes;
  // Borne FP32 pour les pages locales et les résumés, archives CPU séparées.
  const longueurKV=a.contexte+(+$('max-tokens').value||0);
  const att=a.attention_config||{},pageKV=att.page||256,dim=d/tetes;
  let archives=0;
  const fiches=profils.reduce((s,p,i)=>{
    const fen=att.fenetres?.[i]??att.fenetres?.at(-1)??0;
    const dist=att.distantes?.[i]??att.distantes?.at(-1)??0;
    if(!fen)return s+8*p.couches*dim*kv*($('kv-dynamique').checked?Math.max(16,2**Math.ceil(Math.log2(longueurKV))):longueurKV);
    const local=Math.min(longueurKV,fen+(2+dist)*pageKV);
    const mem=dist?p.couches*longueurKV*kv*(att.bits===4?dim+8:att.bits===8?2*dim+8:8*dim):0;
    if(att.cpu)archives+=mem;
    return s+p.couches*8*dim*(kv*local+(dist?Math.ceil(longueurKV/pageKV):0))+(att.cpu?0:mem);
  },0);
  const dynamique=m.int4&&$('etages-dynamiques').checked&&a.etages>1;
  const commun=dynamique?4*(a.vocab*d+2*d*a.etages+Math.max(...profils.map(p=>p.couches*(4*d*d+20*d+p.experts*(d+1)+(a.partage?(2*d+1)*(p.largeurs_partages||2*d)+d:0))))):4*Math.max(0,m.params-experts);
  const base=commun+fiches+1024*mio+jury.memoireChat(a);
  const serveurCompatible=m.int4||contexteHote.chat_memoire;
  const cibleAuto=appareilAux(),besoin=base+(m.int4?plusGrand*16:0);
  const libre=gpu.find(g=>'cuda:'+g.index===cibleAuto&&besoin<.85*g.libre)||
    (!telemetrie?.run?.actif&&choixAux()==='auto'&&gpu.find(g=>'cuda:'+g.index===principale()&&besoin<.85*g.libre));
  const possible=serveurCompatible&&m.params>0&&!a.vision&&libre;
  if(!select.value)select.value='auto';
  const automatique=auto||select.value==='auto';
  const appareil=automatique?(possible?'cuda:'+libre.index:'cpu'):select.value;
  const cpu=appareil==='cpu',carte=gpu.find(g=>'cuda:'+g.index===appareil);
  const budget=cpu?telemetrie?.ressources?.ram?.libre:carte?.libre;
  const marge=Math.max(0,.85*(budget||0)-base);
  const groupe=auto?Math.max(1,Math.min(4,Math.max(...profils.map(p=>p.top_k)),Math.floor(marge/(32*plusGrand)))):+$('int4-groupe').value;
  const cache=cpu?0:auto?Math.max(0,Math.min(1024,Math.ceil(experts*(bf?2:.532)/mio),Math.floor((marge-16*plusGrand*groupe)/mio/2))):+$('int4-cache').value;
  const anticiper=!cpu&&(auto?marge>32*plusGrand*groupe:$('int4-anticiper').checked);
  const estime=base+(cpu?archives:0)+(m.int4?16*plusGrand*groupe+cache*mio+($('prediction').checked&&anticiper?poidsExpert:0):0);
  select.disabled=auto;
  $('int4-groupe').disabled=auto;
  $('int4-cache').disabled=$('int4-anticiper').disabled=auto||cpu;
  for(const id of ['int4-groupe','int4-cache','int4-anticiper','chat-device']){
    const e=$(id);
    if(auto){
      if(e.dataset.manuel===undefined)e.dataset.manuel=e.type==='checkbox'?String(e.checked):e.value;
      if(e.type==='checkbox')e.checked=anticiper;
      else e.value=id==='chat-device'?'auto':id==='int4-cache'?cache:groupe;
    }
  }
  const cible=cpu?'CPU':'GPU '+(carte?.index??'indisponible');
  texteSiChange($('chat-plan'),(auto?'Auto':'Manuel')+' · '+cible);
  texteSiChange($('chat-repere'),'Pas '+n(m.pas)+' · '+n(a.etages)+' étages · contexte de '+n(a.contexte)+' tokens.');
  const raison=!serveurCompatible?'Redémarre Studio pour activer le choix GPU sur les modèles classiques. ':
    automatique&&telemetrie?.run?.actif?'Entraînement en cours. ':automatique&&a.vision?'CPU privilégié pour la vision. ':
    automatique&&cpu&&choixAux()!=='cpu'&&m.params?'Aucune carte admissible avec assez de marge. ':'';
  texteSiChange($('chat-budget'),raison+cible+' · '+(m.params&&!a.vision?'budget estimé '+gio(estime)+' avec 1 Gio de réserve':'budget inconnu')+
    (budget!=null?' · '+gio(budget)+' libres':'')+(archives?trMateriel(' · archives RAM estimées ',' · estimated RAM archive ')+gio(archives):'')+(m.int4&&cpu?' Hors pages de fichiers en RAM.':'')+
    (budget!=null&&estime>budget?' Attention, le modèle risque de dépasser la mémoire libre.':''));
  if(m.int4)texteSiChange($('int4-estimation'),'Un grand spécialiste occupe environ '+n(poidsExpert/mio)+' Mio.'+
    (cpu?'':' Le cache peut en garder environ '+n(Math.floor(cache*mio/poidsExpert))+' de cette taille.'));
  return {appareil,automatique,cache,groupe,anticiper};
}
$('chat-auto').onchange=()=>{
  if(!$('chat-auto').checked)for(const id of ['int4-groupe','int4-cache','int4-anticiper','chat-device']){
    const e=$(id);
    if(e.dataset.manuel===undefined)continue;
    if(e.type==='checkbox')e.checked=e.dataset.manuel==='true';else e.value=e.dataset.manuel;
    delete e.dataset.manuel;
  }
  planChat();
};
for(const id of ['chat-device','int4-cache','int4-groupe','max-tokens'])$(id).addEventListener('input',planChat);
function configurerChat(m){
  const bloc=$('chat-pages'),choix=$('politique-sortie'),mode=$('chat-mode');
  const bascule=bloc.hidden===!!m;
  bloc.hidden=!m;
  $('chat-standard').hidden=!!m;
  $('chat-api').hidden=!!m;
  $('api-int4-note').hidden=!m;
  const configActive=unifie.find(x=>x.id===$('models').value)?.config;
  const limiteJury=$('jury-minimum');
  limiteJury.hidden=!configActive||(!configActive.vision&&configActive.etages>=3);
  limiteJury.textContent=configActive?.vision?'La décision collective est réservée au texte.':configActive?.etages===1?'E0 est seul. Ajoute et entraîne E1 pour comparer deux prédictions.':'La sortie adaptative du jury demande un troisième étage.';
  for(const opt of choix.options)opt.disabled=jury.actif(opt.value)?
    !configActive||configActive.vision||configActive.etages<(opt.value==='adaptatif'?3:2):
    !!m&&m.config.etages<3&&['appris','manuel'].includes(opt.value);
  if(choix.selectedOptions[0]?.disabled)choix.value='complet';
  if(bascule){
    if(m){
      mode.dataset.standard=mode.value;choix.dataset.standard=choix.value;
      mode.value='brut';choix.value='complet';
    }else{
      mode.value=mode.dataset.standard||'assistant';choix.value=choix.dataset.standard||'complet';
    }
    if(choix.selectedOptions[0]?.disabled)choix.value="complet";
    afficherCriteresSortie();
  }
  planChat();
}

function capacitesActives(){
  const m=pageActive();
  $('badge-int4').hidden=$('preparer-int4').hidden=!m;
  $('modele-fiche').disabled=!$('models').value;
  $('models').title=$('models').selectedOptions[0]?.textContent||'';
  document.body.classList.toggle('actif-int4',!!m);
  configurerChat(m);
  afficherCriteresSortie();
  if(m)$('controleur-bilan').textContent=m.config.etages<3?'Sortie complète · il faut trois étages.':bilanControleur(m.controleur);
  $('hf-format').querySelector('[value="bf16"]').disabled=!!m;
  if(m)$('hf-format').value='gguf';
  $('hf-precision').hidden=$('hf-format').value!=='gguf';
  for(const id of ['hf']){
    const vue=$(id);
    for(const enfant of vue.children)if(!enfant.classList.contains('restriction-int4')&&!enfant.contains($('hf-publish'))&&!enfant.contains($('exporter-gguf')))enfant.inert=!!m;
  }
  for(const id of ['partir-sft','auditer-express','auditer-complet','exporter']){
    const b=$(id);if(!b)continue;
    if(m&&!b.hasAttribute('data-bloque-int4')){
      b.dataset.bloqueInt4=String(b.disabled);b.disabled=true;b.title=limiteINT4;
    }else if(!m&&b.hasAttribute('data-bloque-int4')){
      b.disabled=b.dataset.bloqueInt4==='true';delete b.dataset.bloqueInt4;b.title='';
    }
  }
  if(!m&&$('int4-dialog').open)$('int4-dialog').close();
  if(m){
    reperesModele('int4-details',[['Dossier',m.nom],['Dernier pas sauvegardé',n(m.pas)],['Volume',espacesPages[m.volume].chemin],['Paramètres',n(m.params)],['Étages',n(m.config.etages)],['Contexte',n(m.config.contexte)],['Batch',n(m.config.batch)],['Graine',n(m.config.seed)]]);
  }
}
function obstacleCouture(m){
  if(!m||m.config.etages<2||m.config.vision||m.sft||m.type==='Fine-tuné'||m.branche||m.progression||m.checkpoint==='manifest.json')
    return langageModele('Choisis une base texte complète avant SFT, avec au moins deux étages. Assemble les branches séparées avant la couture. Les contextes segmentés sont exclus.','Choose a complete text checkpoint before SFT with at least two stages. Merge separate branches first. Segmented contexts are unsupported.');
  return '';
}
function preparerCouture(id){
  const m=unifie.find(x=>x.id===id);
  quitterPages();
  filtrerBases();
  $('base').value=id;
  if(obstacleCouture(m)){appliquerBase();estimer();return;}
  if(m.int4)preparerInt4(m);
  else reprendreRecette(m);
  const batch=Number(form.elements.batch.value)||1;
  for(const k of ['pas','batch'])delete form.elements[k].dataset.origine;
  const pas=Math.max(1,Math.ceil(1e7/(batch*m.config.contexte)));
  $('long-actif').checked=false;
  regler({mode:'coudre',base:id,reprise_pages:m.int4?m.nom:'',etage_actif:-1,extension:false,
    profondeur:0,auxiliaire:0,rotation:false,placement_global:'auto',workers:'',offload:false,
    geler_llm:false,vision:false,efficacite:null,atelier_corpus:config().atelier_corpus,
    lr_plan:'auto',lr_chauffe:-1,lr_routeur:.5,lr_lion:1,lr_fin:.25,lr_patience:4,lr_reduction:.5,
    lr_auto:true,lr:0.00002,pas,report:Math.max(1,Math.floor(pas/10)),checkpointing:!m.int4});
}
function preparerInt4(m,ajouter=false){
  if(!m)return;
  $('models').value=m.id;
  if(!pageActive())return;
  $('models').onchange();
  $('stockage').value=m.stockage||($('stockage').value==='standard'?'ram':$('stockage').value);
  $('volume-pages').value=m.volume;
  remplirReprises();
  $('reprise-pages').value=m.nom;
  $('avance-modele').open=true;
  $('reprise-pages').onchange(ajouter);remplirReprises();
  location.hash='train';allerEtape(1);
}
$('preparer-int4').onclick=()=>preparerInt4(pageActive());
$('int4-fermer').onclick=()=>$('int4-dialog').close();
$('int4-reprendre').onclick=()=>{$('int4-dialog').close();preparerInt4(pageActive());};
for(const id of ['hf','audit']){
  const note=document.createElement('p');note.className='restriction-int4 guide';note.textContent=limiteINT4;
  $(id).prepend(note);
}
async function chargerModeles(){
  const ticket=++requeteCatalogue;
  const [modeles,volumes]=await Promise.all([api('modeles'),api('stockage')]);
  if(ticket!==requeteCatalogue)return;
  const pages=Object.entries(volumes).flatMap(([volume,v])=>Object.entries(v.reprises).map(([nom,m])=>({
    ...m,id:v.chemin.replace(/\/$/,'')+'/'+nom,nom,volume,int4:true,pas:m.step,alias:nom,code:volume
  }))).sort((a,b)=>b.nom.localeCompare(a.nom));
  espacesPages=volumes;
  const signature=JSON.stringify([modeles,pages]);
  if(signature===modeleSignature){afficherVolumes();return;}
  const standardsModifies=JSON.stringify(catalog)!==JSON.stringify(modeles)||!modeleSignature;
  modeleSignature=signature;catalog=modeles;unifie=[...modeles,...pages];
  efficacite.catalogue(unifie);
  const s=$('models'),ancien=s.value;
  s.replaceChildren(...unifie.map(m=>new Option((m.int4?'['+(m.config.precision_experts||'int4').toUpperCase()+'] '+(m.sft?'SFT · ':m.branche?'Branche E'+m.branche.etage+' · ':m.fusion?'À réaligner · ':'')+m.nom+' · '+tailleModele(m):libelleModele(m,modeles))+' · pas '+n(m.pas),m.id)));
  if(!unifie.length)s.add(new Option('Aucun checkpoint',''));
  if(unifie.some(m=>m.id===ancien))s.value=ancien;
  else if(unifie.some(m=>m.id===telemetrie?.run?.dossier))s.value=telemetrie.run.dossier;
  afficherVolumes();
  capacitesActives();
  const base=$('base'),avant=base.value;
  base.replaceChildren(new Option('Choisir une base',''),...unifie.map(m=>{
    if(!m.int4)return new Option(libelleModele(m,modeles),m.id);
    const opt=new Option('['+(m.config.precision_experts||'int4').toUpperCase()+'] '+m.nom+' · '+tailleModele(m)+' · pas '+n(m.pas),m.id);
    opt.dataset.int4='1';return opt;
  }));
  filtrerBases();
  if(unifie.some(m=>m.id===avant))base.value=avant;
  if(!standardsModifies){
    if(ancien!==s.value)s.onchange();
    return;
  }
  if(form.elements.mode.value!=='nouveau'&&!$('base').value){
    const basePreset=presets[presetActif]?.base_preset;
    $('base').value=basePreset?baseCompatible(basePreset):pageActive()?'':$('models').value;
  }
  $('modele-fiche').disabled=!$('models').value;
  actualiserConnexionApi();
  appliquerBase();estimer();imageDisponible();actualiserControleur();if(location.hash==='#hf') planifierFiche();
  if(!pageActive()&&location.hash==='#audit'&&auditVue.catalogue&&!auditVue.modele)
    choisirAudit($('models').value).catch(message);
}
function navigation(){
  const cible=document.querySelector(location.hash||'#train');
  const vue=cible?.classList.contains('view')?cible:$('train');
  document.querySelectorAll('.view').forEach(e=>e.hidden=e!==vue);
  document.querySelectorAll('.rail nav a').forEach(a=>a.setAttribute('aria-current',a.hash==='#'+vue.id?'page':'false'));
  $('page-title').textContent=vue.querySelector('h1').textContent;
  afficherContexteMachine();
  if(vue.id==='hf')planifierFiche();
  if(vue.id==='audit')chargerAudits().then(()=>!pageActive()&&choisirAudit(auditVue.modele||$('models').value)).catch(message);
}
window.addEventListener('hashchange',navigation);
function reprendreRecette(modele){
  const {device,workers,objectif,cycle_etages,cycle_memes_lots,cycle_sft_passages,...reglages}=modele.recette||{};
  const rejeu=modele.cycle_rejeu;
  const etage=rejeu?(rejeu.sft?'cycle-sft':'cycle-rejeu'):
    cycle_sft_passages!=null?'cycle-sft':cycle_memes_lots?'cycle-rejeu':cycle_etages?'cycle':modele.etage_actif??-1;
  const restant=objectif-modele.pas;
  const passSft=rejeu?.reglages?.cycle_sft_passages??cycle_sft_passages;
  const batchSauvegarde=rejeu?.reglages?.batch??reglages.batch;
  regler({mode:'resume',base:modele.id,extension:false,lr_auto:true,vision:Boolean(modele.config.vision),
    ...reglages,recits:restant>0?reglages.recits:null,experience:restant>0?reglages.experience:null,etage_actif:etage,
    ...(Number.isSafeInteger(restant)&&restant>0&&!cycle_etages&&passSft==null?{pas:restant}:{}),
    ...(rejeu?{...rejeu.reglages,pas:rejeu.pas}:{}),
    ...(passSft!=null?{cycle_sft_passages:passSft}:{})});
  const recetteInfo=modele.recette_partielle!==false
    ? 'Ancien checkpoint · les réglages retrouvés ont été appliqués. Vérifie le corpus et les options restantes.'
    : 'Réglages du dernier run chargés. Vérifie le périphérique et les workers de cette machine.';
  const batchInfo=Number.isInteger(batchSauvegarde)
    ? ' Batch repris · '+n(batchSauvegarde)+(rejeu?' · requis pour rejouer les lots du cycle en cours.':' · modifiable avant le lancement.')
    : ' Taille du batch absente du checkpoint.';
  texteSiChange($('recette-reprise-info'),recetteInfo+batchInfo);
}

// Le pas affiché en direct peut précéder de plusieurs paquets la sauvegarde durable.
function raisonReprise(m,cartes,t){
  const r=m.recette;
  if(!Number.isSafeInteger(r?.objectif)||m.recette_partielle)
    return t('Objectif ou réglages incomplets. Vérifie le corpus et indique les pas à ajouter.','Missing target or settings. Check the corpus and enter additional steps.');
  if(r.objectif<=m.pas)return t('Objectif atteint. Pour aller plus loin, choisis un nouveau budget.','Target reached. To continue, set a new budget.');
  if(m.cycle_rejeu||m.progression||m.branche||m.fusion||r.cycle_etages||r.cycle_sft_passages!=null||r.workers||r.experience||r.efficacite?.machines>1)
    return t('Ce parcours spécial demande de vérifier les phases et les machines avant de repartir.','Review the phases and devices for this special run before restarting.');
  const device=r.device==='cuda'?'cuda:0':r.device;
  if(device!=='cpu'&&!cartes.some(g=>'cuda:'+g.index===device))
    return t('Le GPU enregistré est absent. Choisis un autre périphérique.','Saved GPU unavailable. Choose another device.');
  return '';
}
let repriseEnCours=false;
function carteReprise(id,m,run){
  const el=$(id),t=trMateriel;
  el.hidden=!m;
  if(!m)return;
  const r=m.recette,objectif=r?.objectif,actif=run?.actif;
  const raison=raisonReprise(m,telemetrie?.ressources?.gpu||[],t);
  const nombre=v=>v.toLocaleString(document.documentElement.lang);
  const titre=(id==='suite-accueil'?t('Dernière sauvegarde · ','Latest checkpoint · '):'')+(m.int4?(m.config.precision_experts||'int4').toUpperCase()+' · ':'')+(m.int4?m.nom:libelleModele(m,catalog));
  const reste=objectif>m.pas?nombre(objectif-m.pas)+t(' pas restants',' steps left'):'';
  const progress=t('Pas sauvegardé ','Saved step ')+nombre(m.pas)+(objectif?' / '+nombre(objectif):'');
  const statut=actif?t('Un entraînement tourne déjà. Utilise « Pause avec sauvegarde » en télémétrie et attends la fin de l’écriture.','Training is active. Use “Pause and save” in Telemetry and wait for the save to finish.'):
    !contexteHote.continuation?t('Redémarre le Studio pour activer la reprise directe.','Restart Studio to enable one-click resume.'):raison;
  const device=r?.device==='cuda'?'cuda:0':r?.device;
  const cible=telemetrie?.ressources?.gpu?.find(g=>'cuda:'+g.index===device)?.nom||device;
  const source=r?.data||r?.train_file||r?.hf_dataset;
  const infos=[progress,reste,r?.batch?'Batch '+r.batch:'',cible].filter(Boolean).join(' · ');
  const modifier=t('Reprendre avec modifications','Resume with changes');
  const aide=t('Continuer reprend les poids, l’optimiseur et les données de la sauvegarde jusqu’à la cible initiale. Avec modifications, tu peux vérifier les réglages avant de lancer. Le budget indique les pas à ajouter.','Continue restores weights, optimizer and data from the checkpoint up to the original target. Resume with changes lets you review settings before starting. The budget counts additional steps.');
  htmlSiChange(el,'<strong>'+esc(titre)+'</strong><p>'+esc(infos)+'</p>'+(source?'<small>'+esc(t('Corpus · ','Dataset · ')+source)+'</small>':'')+
    '<p class="hint">'+esc(statut||aide)+'</p><div class="actions"><button type="button" class="primary" data-suite>'+t('Continuer à l’identique','Continue training')+'</button><button type="button" data-modifier>'+modifier+'</button></div>');
  const suite=el.querySelector('[data-suite]'),mod=el.querySelector('[data-modifier]');
  const proposer=m.int4&&!statut&&telemetrie?.ressources?.gpu?.some(g=>'cuda:'+g.index===device&&g.triton);
  let rapide=el.querySelector('[data-rapide]');
  if(proposer&&!rapide){
    rapide=document.createElement('button');
    rapide.type='button';rapide.dataset.rapide='';
    suite.after(rapide);
    const note=document.createElement('small');
    note.textContent=t('Experts adaptatifs · kernels adaptatifs, cache prédictif et retour direct expérimental. Même budget de cache, mêmes tranches. Les arrondis peuvent varier.','Adaptive experts · adaptive kernels, predictive cache and experimental direct backward. Same cache budget and slice size. Rounding may vary.');
    el.append(note);
    rapide.textContent=t('Continuer avec experts adaptatifs','Continue with adaptive experts');
  }
  if(rapide){
    rapide.hidden=!proposer;
    rapide.disabled=!!statut||repriseEnCours;
    rapide.onclick=()=>lancerSuite(true);
  }
  suite.disabled=!!statut||repriseEnCours;
  mod.disabled=!!actif||repriseEnCours;
  mod.onclick=()=>modifierReprise(m);
  suite.onclick=()=>lancerSuite(false);
  const lancerSuite=async(experts_adaptatifs)=>{
    if(repriseEnCours||suite.disabled)return;
    repriseEnCours=true;suite.disabled=mod.disabled=true;message('');
    try{
      await api('continuer',{modele:m.id,pas:m.pas,objectif,experts_adaptatifs});
      $('source-courbes').value='auto';location.hash='run';await poll();
    }catch(e){message(e);}
    finally{repriseEnCours=false;}
  };
}
function modifierReprise(m){
  conserverDossier('');
  for(const k of ['pas','batch'])delete form.elements[k].dataset.origine;
  if(m.int4)preparerInt4(m);
  else{
    reprendreRecette(m);
    location.hash='train';allerEtape(1);
  }
  const r=m.recette;
  if(r?.objectif>m.pas&&!m.cycle_rejeu&&!r.cycle_etages&&r.cycle_sft_passages==null&&!m.progression){
    $('sft-auto').checked=false;
    form.elements.pas.value=r.objectif-m.pas;
    if(r.report)form.elements.report.value=r.report;
    estimer();
  }
}

function selectionnerPalier(mode){
  const {modele}=cibleCourbes(telemetrie?.run);
  if(!modele)return;
  if(modele.int4)return;
  regler({mode,base:modele.id,extension:false,lr_auto:true,etage_actif:-1});
  location.hash='train';allerEtape(1);
}
$('refine').onclick=()=>selectionnerPalier('finetune');
function verifierVersionStudio(){
  if(!contexteHote.syncro_v2)throw new Error('Relance le serveur Studio après la fin du run actuel pour activer ces nouvelles options.');
}
action('lancer',async()=>{
  if(modeleSimple()&&(constructionUI.validation!==cleConstruction(config())||obstacleModele(config()))){
    allerEtape(1);
    throw Error(langageModele('Vérifie le modèle et valide le résultat prévu avant de lancer.','Review and confirm the model preview before starting.'));
  }
  const invalide=[...form.elements].find(e=>e.willValidate&&!e.validity.valid&&!e.closest('.source[hidden]'));
  if(invalide){
    if(invalide.closest('#construction-resultat')){
      const cible=invalide.closest('#construction-machine')?'machine':invalide.closest('#coordination-int4')?'joint':invalide.closest('#cadence-ram')?'sauvegarde':invalide.closest('#reglages-pages')?'transferts':'architecture';
      constructionUI.page=Math.max(2,questionsModele(config(),form.elements.mode.value,langageModele).findIndex(q=>q.id===cible));
    }
    const page=Number(invalide.closest('[data-etape]').dataset.etape);
    allerEtape(page);
    if(modeleSimple()&&[2,3].includes(page)){
      const q=questionsAtelier(page,config(),langageModele).find(item=>item.zones.some(zone=>zone.contains(invalide)));
      if(q)changerQuestion(page,q.id);
    }
    for(let el=invalide.closest('details');el;el=el.parentElement.closest('details'))el.open=true;
    invalide.reportValidity();return;
  }
  if(pagePlan!==4)return;
  const c=config();
  verifierDossier(c);
  if(estSft(c)&&demandePasSft(c)){
    const bilan=mesurePasSft.cle===JSON.stringify(demandePasSft(c))&&mesurePasSft.bilan;
    if(!bilan&&$('sft-auto').checked){
      allerEtape(3);throw Error('Budget SFT en attente. Vérifie la mesure ou passe au réglage manuel.');
    }
    if(bilan&&c.batch*c.pas>2*bilan.fenetres&&!$('sft-confirmer').checked){
      allerEtape(4);throw Error('Confirme les relectures du corpus SFT dans le bilan.');
    }
  }
  if(c.atelier_corpus?.pedagogie==='domaine'&&!contexteHote.generaliste_v1)throw Error('Redémarre le Studio pour activer le lecteur multilingue.');
  if((c.efficacite||c.atelier_corpus?.pedagogie||c.atelier_corpus?.proches)&&!contexteHote.efficacite_v1)throw Error('Redémarre le Studio pour activer les options d’apprentissage.');
  const erreurEff=efficacite.erreur(c);
  if(erreurEff)throw Error(erreurEff);
  if(globalInt4(c)&&!contexteHote.gradient_pagine)throw Error('Redémarre le Studio pour activer le placement global INT4.');
  if(!c.contexte_direct&&!contexteHote.laboratoire)throw Error('Redémarre le Studio pour désactiver la réinjection.');
  if(c.recits!=null&&!contexteHote.recits_v1)throw Error('Redémarre le Studio pour utiliser les récits locaux.');
  const repriseGradient=catalog.find(m=>m.id===c.base)?.gradient;
  const deja=c.experience&&repriseGradient?.experience===c.experience?repriseGradient.pas:0;
  if(c.experience&&(c.mode!=='resume'||(!deja&&!c.base.endsWith('· 0788c'))||c.pas!==1832-deja||c.batch!==16||c.refresh!==10||c.report!==250||c.seed!==19||c.profondeur!==({A:1,B:0,C:2})[c.experience]||c.auxiliaire||c.rotation||c.collectif||c.controleur_auto||!c.checkpointing||!c.lr_auto||!c.atelier_corpus?.packing||c.hf_dataset!==recetteNarrative||c.compile||c.offload||c.adam8bit||c.moteur!=='adamw'))throw Error('Le protocole a changé. Quitte le protocole figé dans Budget.');
  if((c.profondeur!==1||c.experience)&&!contexteHote.gradient_groupes)throw Error('Redémarre le Studio pour activer le gradient partagé et les lots figés.');
  if(correctionsPages(c).length){
    afficherCorrectionsPages(c);
    $('corrections-pages').scrollIntoView({block:'center'});
    return;
  }
  if(c.stockage!=='standard'&&!contexteHote.pages_int4)throw new Error('Redémarre Studio pour activer le stockage paginé.');
  const motif=assistantGuide.verifier(c);
  if(motif){$('guide-modele').open=true;allerEtape(1);throw new Error(motif);}
  if(c.mode!=='nouveau'&&!c.base){allerEtape(1);throw new Error('Choisis un modèle de départ.');}
  if(c.collectif&&!contexteHote.collectif)throw new Error("Redémarre Studio pour activer la calibration collective.");
  if(c.atelier_corpus&&!contexteHote.atelier_corpus)throw new Error('Mets à jour le serveur Studio pour utiliser l’atelier de corpus.');
  if(!(c.hf_dataset||c.train_file||c.data).trim()){allerEtape(2);throw new Error('Choisis les données d’entraînement.');}
  if(!$('aide-pas-sft').hidden&&demandePasSft(c)&&mesurePasSft.cle===JSON.stringify(demandePasSft(c))){
    if(mesurePasSft.encours)throw new Error('Analyse en cours. Attends le résultat avant le lancement.');
    if(!mesurePasSft.bilan&&mesurePasSft.etat?.includes('Aucune fenêtre')){
      allerEtape(2);throw new Error(mesurePasSft.etat);
    }
  }
  if(!form.elements.consolidation.disabled&&!form.elements.consolidation.checkValidity()){
    allerEtape(3);form.elements.consolidation.reportValidity();return;
  }
  if(!contexteHote.automatismes&&(c.cycle_etages||c.cycle_sft_passages!==null||c.etages>=3))
    throw new Error('Redémarre Studio pour appliquer les réglages de consolidation et du contrôleur.');
  if(c.porte_contexte||c.consolidation)verifierVersionStudio();
  if(c.collectif?.continu&&!contexteHote.arbitre_continu)throw Error('Redémarre le Studio pour activer les arbitres en continu.');
  if(c.collectif?.contextuel&&!contexteHote.arbitre_contextuel)throw Error('Redémarre le Studio après le run pour activer l’attention croisée.');
  await api('run',c);location.hash='run';await poll();
});
action('pause',async()=>{await api('run/pause',{});await poll();});
action('stop',async()=>{await api('run/stop',{});await poll();});

function cyclesMesures(historique){
  const cycles=[];
  let phases=null, phase=null;
  for(const mesure of historique){
    const indices=mesure.pertes_etages.flatMap((bpb,i)=>Number.isFinite(bpb)?[i]:[]);
    if(indices.length!==1||mesure.pertes_etages.length===1){phases=phase=null;continue;}
    const [etage]=indices;
    const debut=Number.isInteger(mesure.debut_phase)?mesure.debut_phase:null;
    if(!phase||etage!==phase.etage||(debut!==null&&debut!==phase.debut)){
      if(!phases||etage<=phase.etage){
        phases=[];
        cycles.push(phases);
      }
      phase={etage,debut:debut??mesure.step,lignes:[]};
      phases.push(phase);
    }
    phase.lignes.push(mesure);
  }
  return cycles;
}

let dernierRoutage={};
function afficherCharges(t){
  const mesures=t.charge_experts_etages||[], select=$('routage-etage');
  const indices=mesures.flatMap((charge,i)=>charge?.length?[i]:[]);
  const valeur=select.value;
  htmlSiChange(select,indices.map(i=>'<option value="'+i+'">Étage '+i+' · '+mesures[i].length+' experts</option>').join(''));
  select.value=indices.some(i=>String(i)===valeur)?valeur:indices.at(-1)??'';
  $('routage-etage-label').hidden=!indices.length;
  const charges=mesures[select.value]||t.charge_experts||[], seuil=charges.length?50/charges.length:0;
  htmlSiChange($('experts'),charges.length?charges.map((x,i)=>'<div class="expert '+(x<seuil?'off':'')+'"><span>E'+(i+1)+'</span><div class="meter"><div style="width:'+Math.min(100,Math.max(0,100*x/Math.max(...charges,1)))+'%"></div></div><span title="'+(x<seuil?'Sous la moitié de la part uniforme':'')+'">'+n(x)+' %</span></div>').join(''):'<p class="hint">Aucune mesure de routage.</p>');
}
$('routage-etage').onchange=()=>afficherCharges(dernierRoutage);

let cleSuiviChinchilla='';
async function afficherSuiviChinchilla(modele){
  const cle=modele?JSON.stringify([modele.id,modele.pas]):'vide';
  if(cle===cleSuiviChinchilla)return;
  cleSuiviChinchilla=cle;
  $('chinchilla-run-graph').hidden=true;
  htmlSiChange($('chinchilla-run-etages'),'');
  texteSiChange($('chinchilla-run-info'),modele?'Chargement du checkpoint…':'Aucun checkpoint sauvegardé pour cette sélection.');
  if(modele?.int4){
    texteSiChange($('chinchilla-run-info'),modele.tokens!=null?n(modele.tokens)+' tokens lus au pas '+n(modele.pas):'INT4 · pas sauvegardé '+n(modele.pas)+' · historique par étage indisponible.');
    return;
  }
  let suivi;
  try{
    suivi=modele?await api('chinchilla?modele='+encodeURIComponent(modele.id)):null;
  }catch(e){
    if(cle===cleSuiviChinchilla)texteSiChange($('chinchilla-run-info'),e.message);
    return;
  }
  if(cle!==cleSuiviChinchilla)return;
  const historique=suivi?.historique||[], dernier=historique.at(-1), graphe=$('chinchilla-run-graph');
  graphe.hidden=!dernier;
  if(!dernier){
    texteSiChange($('chinchilla-run-info'),'Sélectionne un modèle de pré-entraînement avec un historique de tokens.');
    htmlSiChange($('chinchilla-run-etages'),'');
    return;
  }
  const {cible}=suivi, pct=val=>n(100*val/cible)+' %';
  const taux=remplissageObserve(modele);
  texteSiChange($('chinchilla-run-info'),libelleModele(modele,catalog)+' · Repère dense : '+n(cible)+
    ' tokens. Le taux du modèle correspond à l’étage le moins exposé. Les phases séquentielles créditent uniquement l’étage entraîné.');
  htmlSiChange($('chinchilla-run-etages'),tiles([
    ['Tokens lus dans le corpus',n(dernier.tokens_lus)],
    ...(taux?[['Remplissage moyen estimé',n(100*taux)+' %'],['Tokens par pas',n(modele.tokens_vus/modele.pas)]]:[]),
    ['Modèle · minimum',pct(Math.min(...dernier.tokens))],
    ...dernier.tokens.map((val,i)=>['E'+i,pct(val)+' · '+n(val)+' tokens vus'])
  ]));
  const debut=historique[0].pas, fin=dernier.pas;
  const maximum=Math.max(1,...dernier.tokens);
  const x=pas=>42+648*(pas-debut)/Math.max(1,fin-debut);
  const y=val=>124-102*val/maximum;
  htmlSiChange(graphe,dernier.tokens.map((_,i)=>'<polyline fill="none" stroke="'+palettes[i%palettes.length]+
    '" stroke-width="2" points="'+historique.map(r=>x(r.pas)+','+y(r.tokens[i])).join(' ')+'"><title>Étage '+i+
    '</title></polyline>').join('')+'<text x="42" y="146" fill="#a1adba" font-size="12">'+n(debut)+
    ' pas</text><text x="690" y="146" text-anchor="end" fill="#a1adba" font-size="12">'+n(fin)+' pas</text>');
}

function cibleCourbes(run){
  const choix=$('source-courbes').value;
  const direct=choix==='run'||choix==='auto'&&Boolean(run?.actif);
  const id=direct?run?.dossier:$('models').value;
  return {direct,modele:unifie.find(m=>m.id.replaceAll('\\','/')===id?.replaceAll('\\','/'))};
}

let historiqueCourbes={cle:null,lignes:null}, derniereMesureCourbes={};
function afficherPertinence(lignes){
  const zone=$('dialogue-suivi'),en=document.documentElement.lang==='en';
  const t=(fr,an)=>en?an:fr;
  const points=lignes.filter(x=>x.pertinence?.version==='dialogue-fr-1');
  const dernier=lignes.at(-1),p=dernier?.pertinence;
  zone.hidden=!p;
  if(!p)return;
  if(p.indisponible||!points.length){
    texteSiChange(zone,t('Pertinence indisponible · mémoire GPU insuffisante','Relevance unavailable · insufficient GPU memory'));
    delete zone.dataset.contenu;
    return;
  }
  const signature=JSON.stringify([en,points.map(x=>[x.step,x.pertinence]),dernier.suivi_sft]);
  if(zone.dataset.signature===signature&&zone.dataset.contenu)return;
  zone.dataset.signature=signature;
  const labels={intention:t('Intention','Intent'),rappel:t('Rappel','Recall'),relance:t('Relance','Follow-up')};
  const ratio=a=>a[1]?a[0]+' / '+a[1]:'—';
  const score=s=>ratio([s.reussites,s.evaluees]);
  const cards=Object.entries(labels).map(([id,label])=>'<div class="metric"><small>'+label+'</small><strong>'+ratio(p.domaines[id])+'</strong></div>').join('');
  const exemples=p.exemples||[];
  const serie=points.map((r,i)=>{
    const x=points.length===1?300:8+i*584/(points.length-1);
    const y=95-86*r.pertinence.reussites/r.pertinence.total;
    return r.pertinence.evaluees===r.pertinence.total?[x,y]:null;
  });
  const graph=serie.map((xy,i)=>xy?((serie[i-1]?'<line x1="'+serie[i-1][0]+'" y1="'+serie[i-1][1]+'" x2="'+xy[0]+'" y2="'+xy[1]+'" stroke="currentColor" stroke-width="2"/>':'')+
    '<circle cx="'+xy[0]+'" cy="'+xy[1]+'" r="4" fill="currentColor"><title>'+points[i].step+' · '+score(points[i].pertinence)+'</title></circle>'):'').join('');
  const suivi=dernier.suivi_sft;
  const etat=suivi?'<p>'+t('Meilleur BPB au pas ','Best BPB at step ')+n(suivi.pas)+' · '+n(suivi.sans_gain)+'/3 '+t('validations sans amélioration','checks without improvement')+'</p>':'';
  const historique=points.slice().reverse().map(r=>'<li>'+t('Pas ','Step ')+n(r.step)+' · '+score(r.pertinence)+' · BPB '+n(r.validation_bpb)+'</li>').join('');
  const sorties=exemples.map(e=>'<article><b>'+esc(e.question)+'</b><p>↳ '+esc(e.texte||'—')+'</p></article>').join('');
  const ouvert=zone.querySelector('details')?.open;
  htmlSiChange(zone,'<div class="panel-title"><h2>'+t('Pertinence conversationnelle','Conversational relevance')+'</h2><strong>'+score(p)+'</strong></div>'+
    '<p>'+t('Dernier étage · le modèle doit préférer la bonne réponse dans les deux versions de chaque paire.','Final stage · the model must prefer the correct answer in both versions of each pair.')+'</p>'+
    '<div class="summary">'+cards+'</div>'+
    (p.evaluees<p.total?'<p>'+t('Mesure partielle. Paires exclues pour longueur, vocabulaire ou score invalide.','Partial result. Some pairs exceeded context or had invalid tokens or scores.')+'</p>':'')+
    (graph?'<svg aria-hidden="true" viewBox="0 0 600 104" style="width:100%;max-height:140px;color:var(--mint)">'+graph+'</svg>':'')+
    '<p class="hint">'+t('Validations successives · de 0 à 12 paires réussies. Les mesures incomplètes sont omises de la courbe.','Successive checks · 0 to 12 pairs correct. Incomplete checks are omitted from the plot.')+'</p>'+etat+
    '<h3>'+t('Réponses du pas ','Responses at step ')+n(dernier.step)+'</h3><p class="hint">'+t('Sans tirage, 12 tokens au maximum. Un mot attendu ne suffit pas à prouver la compréhension. Seul le BPB pilote l’arrêt.','Greedy decoding, up to 12 tokens. An expected word alone does not demonstrate understanding. Only BPB controls early stopping.')+'</p>'+
    '<p>'+t('Indices attendus retrouvés','Expected clues found')+' · '+ratio([exemples.filter(e=>e.indice).length,exemples.length])+'</p>'+
    '<div lang="fr" class="fields">'+sorties+'</div><details'+(ouvert?' open':'')+'><summary>'+t('Historique des mesures','Measurement history')+'</summary><ul>'+historique+'</ul></details>');
}
function afficherCourbes(run){
  const {direct,modele}=cibleCourbes(run);
  mesuresCompetences.suivre(modele,run);
  const cle=direct?'run:'+run?.id:JSON.stringify([modele?.id,modele?.pas]);
  texteSiChange($('courbes-source-info'),direct
    ? (run?'Courbes du run · '+(modele?libelleModele(modele,catalog):run.dossier.split('/').at(-1)):'Aucun run suivi dans cette session.')
    : (modele?'Courbes du checkpoint · '+libelleModele(modele,catalog)+' · '+n(modele.pas)+' pas':'Aucun modèle sélectionné.'));
  if(cle!==historiqueCourbes.cle){
    historiqueCourbes={cle,lignes:null};
    masques.clear();
    graphiqueSignature='';
    texteSiChange($('chart-detail'),'');
    if(!direct&&modele?.int4&&!contexteHote.courbes_int4){
      historiqueCourbes.lignes=run?.dossier===modele.id?run.historique?.filter(r=>r.step<=modele.pas):[];
      if(!historiqueCourbes.lignes?.length)texteSiChange($('chart-detail'),'Historique INT4 disponible uniquement pour le run suivi.');
    }else if(!direct&&modele){
      const demande=historiqueCourbes;
      api('modeles/historique?modele='+encodeURIComponent(modele.id)).then(lignes=>{
        if(historiqueCourbes!==demande)return;
        demande.lignes=lignes;
        afficherCourbes(telemetrie?.run);
      }).catch(e=>{if(historiqueCourbes===demande)texteSiChange($('chart-detail'),e.message);});
    }
  }
  const lignes=direct?run?.historique:historiqueCourbes.lignes;
  afficherTauxPages(lignes||[],direct?run?.direct?.taux_pages:null);
  derniereMesureCourbes=direct?run?.courant||{}:lignes?.at(-1)||{};
  afficherCroissance((direct&&run?.direct?.croissance)||derniereMesureCourbes.croissance||modele?.croissance);
  efficacite.afficher((direct&&run?.direct?.efficacite)||derniereMesureCourbes.efficacite||(!direct&&modele?.efficacite));
  const grad=(direct&&run?.direct?.gradient)||derniereMesureCourbes.gradient||(!direct&&modele?.gradient);
  const gradZone=$('gradient-direct');
  gradZone.hidden=!grad;
  if(grad){
    const mesure=derniereMesureCourbes.gradient||grad;
    const placement=grad.placement;
    const nomPlacement=({resident:'Global résident',pagine:'Global paginé',local:'Local',hybride:'Hybride'})[placement];
    const suivi=nomPlacement?'<p><strong>'+nomPlacement+'</strong> · '+esc(grad.raison||'choix de la profondeur')+'</p>'+
      (grad.resident_octets?'<small>Pics estimés · résident '+gio(grad.resident_octets)+' · paginé '+gio(grad.pagine_octets)+(grad.budget_gpu?' · budget '+gio(grad.budget_gpu):'')+'</small>':'')+
      (placement==='pagine'?'<p>Paquet · '+n(grad.recalculs||0)+' recalculs · '+gio(grad.relais_octets||0)+' de relais en RAM · '+n(grad.ecritures_etages||0)+' écritures d’étages sur disque</p><small>Aller '+temps(grad.aller_s||0)+' · perte finale et retour '+temps(grad.retour_s||0)+' · transferts inclus</small>':''):'';
    htmlSiChange(gradZone,'<h2>Trajet de la correction</h2>'+suivi+dessinerGradient(grad.groupes)+'<p>Poids intermédiaire · '+n(grad.auxiliaire)+(mesure.pic_gpu?' · pic GPU alloué '+gio(mesure.pic_gpu):'')+'</p>'+(mesure.sha?'<small>Lots figés SHA-256 · '+esc(mesure.sha)+'</small>':''));
  }
  const recit=(direct&&run?.direct?.recits)||derniereMesureCourbes.recits;
  const zoneRecits=$('recits-live');
  zoneRecits.hidden=!recit;
  if(recit){
    const sc=recit.scores,score=k=>sc[k]?.join('/')||'—';
    const pts=(lignes||[]).filter(x=>x.recits?.sha===recit.sha&&x.recits.scores.total);
    const courbe=pts.map(x=>'<span title="Pas '+n(x.step)+' · '+x.recits.scores.total.join('/')+'" style="flex:1;background:#70dfcd;min-height:2px;height:'+100*x.recits.scores.total[0]/x.recits.scores.total[1]+'%"></span>').join('');
    htmlSiChange(zoneRecits,'<h2>Cohérence · scènes réservées · '+score('total')+'</h2><p>B avant reprise · 4/24. Chaque paire exige deux choix corrects. Les 12 scènes sont testées avec et sans digression.</p>'+tiles(['But','Cause','Identité','Position','Engagement','État','court','long'].map(k=>[k,score(k)]))+'<div style="height:84px;display:flex;align-items:end;gap:3px;margin:12px 0">'+courbe+'</div><small>Une barre par validation · hauteur maximale 24/24 · '+n(recit.part)+' % de scènes construites. Un bon score demande encore confirmation en génération libre.</small>');
  }
  jury.telemetrie(direct,modele,run);
  atelierCorpus.suivre((direct&&run?.direct?.corpus)||derniereMesureCourbes.corpus||(!direct&&modele?.corpus));
  const int4=!!(modele?.int4||derniereMesureCourbes.stockage||lignes?.[0]?.stockage);
  tracer(lignes||[],int4);
  afficherPertinence(lignes||[]);
  afficherEmpreintes(modele,derniereMesureCourbes);
  dernierRoutage=(lignes||[]).findLast(r=>r.charge_experts?.length||r.charge_experts_etages?.some(v=>v?.length))||{};
  afficherCharges(dernierRoutage);
  $('experts').hidden=int4&&dernierRoutage.step==null;
  const t=trMateriel, croissance=derniereMesureCourbes.croissance||modele?.croissance;
  const ancien=croissance?.dernier;
  texteSiChange($('info-routage'),dernierRoutage.step!=null?
    t('Pas ','Step ')+n(dernierRoutage.step)+t(' · part des choix sur la validation. Une faible part ne suffit pas à prouver qu’un expert est inutile.',' · share of validation routes. A small share alone does not mean an expert is useless.'):
    int4?(ancien&&Number.isFinite(ancien.faibles)?n(ancien.faibles)+' / '+n(croissance.experts)+t(' experts sous la moitié de la part uniforme au dernier étage, pas ',' experts below half the uniform share in the last stage at step ')+n(ancien.pas)+'. ':'')+
      t('Le détail par expert nécessite un relevé du nouveau moteur.','Per-expert shares require a reading from the updated engine.'):'');
  afficherControleur(modele?.int4&&modele.controleur?{step:modele.pas,controleur:modele.controleur}:derniereMesureCourbes);
  const joint=derniereMesureCourbes.consolidation;
  $('suivi-consolidation').hidden=!joint;
  if(joint)texteSiChange($('suivi-consolidation'),'Consolidation E'+(joint.etage-1)+' + E'+joint.etage+' · '+
    (joint.pas?n(joint.pas)+' pas à partir du pas global '+n(joint.debut):joint.automatique?'ignorée par sécurité mémoire':'désactivée'));
  afficherSuiviChinchilla(modele);
}
$('source-courbes').onchange=afficherRun;
$('zoom-pertes').onchange=$('unite-pertes').onchange=$('lissage-pertes').onchange=$('chart-axe').onchange=$('chart-cycle').onchange=()=>afficherCourbes(telemetrie?.run);

function afficherEmpreintes(modele,mesure){
  const bouton=$('voir-validation-hf');
  const id=modele?.id||'';
  if(bouton.dataset.modele!==id){
    bouton.dataset.modele=id;
    $('extraits-validation').replaceChildren();
  }
  bouton.hidden=!modele?.recette?.hf_dataset;
  const select=$('reference-donnees'), avant=select.value;
  const actuel=mesure.empreintes||modele?.empreintes;
  const rang=mesure.empreintes?mesure.step:modele?.pas;
  const autres=catalog.filter(m=>m.id!==modele?.id&&actuel?.train&&rang>actuel.depart&&m.empreintes?.train&&m.pas===rang&&m.empreintes.depart===actuel.depart);
  $('donnees-verification').hidden=!autres.length;
  htmlSiChange(select,'<option value="">Choisir un checkpoint</option>'+autres.map(m=>
    '<option value="'+esc(m.id)+'">'+esc(libelleModele(m,catalog)+' · pas '+n(m.pas))+'</option>').join(''));
  if(autres.some(m=>m.id===avant))select.value=avant;
  const ref=autres.find(m=>m.id===select.value);
  const a=actuel,b=ref?.empreintes,pas=rang;
  const graine=a?.seed??modele?.recette?.seed;
  texteSiChange($('titre-empreintes'),'Comparer les données · graine '+(graine??'inconnue')+' · pas '+n(pas));
  const champ=(titre,hash)=>'<p><strong>'+titre+'</strong><br><code>'+esc(hash)+'</code></p>';
  htmlSiChange($('hash-donnees'),a?champ('Lots du pas '+n(a.depart+1)+' au pas '+n(pas),a.train)+
    champ('Validation',a.validation)+champ('Tokenizer',a.tokenizer):'');
  let verdict='Sélectionne un autre checkpoint au même pas pour vérifier la comparaison.';
  if(!a||pas<=a.depart)verdict='Aucun lot vérifiable à ce pas. Les anciens checkpoints ne permettent pas de reconstituer les empreintes.';
  else if(ref){
    const prefixe='Référence · graine '+(b?.seed??ref.recette?.seed??'inconnue')+' · pas '+n(ref.pas)+'. ';
    if(!b)verdict=prefixe+'Ce checkpoint ne contient pas d’empreintes.';
    else if(pas!==ref.pas||a.depart!==b.depart)verdict=prefixe+'Les intervalles de pas diffèrent. Comparaison des lots impossible.';
    else{
      const differences=['tokenizer','validation','train'].filter(k=>a[k]!==b[k]).map(k=>k==='train'?'lots d’entraînement':k);
      verdict=prefixe+(differences.length?'Différences détectées · '+differences.join(', ')+'.':
        'Mêmes lots tokenisés dans le même ordre, même validation et même tokenizer du pas '+n(a.depart+1)+' au pas '+n(pas)+'.');
    }
  }
  texteSiChange($('verdict-donnees'),verdict);
}
action('voir-validation-hf',async()=>{
  const bouton=$('voir-validation-hf'), id=bouton.dataset.modele, zone=$('extraits-validation');
  zone.textContent='Lecture de la validation…';
  try{
    const r=await api('modeles/validation-hf?modele='+encodeURIComponent(id));
    if(bouton.dataset.modele!==id)return;
    zone.textContent='Fenêtres de validation décodées, réservées à l’évaluation du modèle.';
    for(const texte of r.extraits){
      const p=document.createElement('p');
      p.textContent=texte;
      zone.append(p);
    }
  }catch(e){if(bouton.dataset.modele===id)zone.textContent=e.message;}
});
$('reference-donnees').onchange=()=>afficherCourbes(telemetrie?.run);
function afficherControleur(mesure){
  const b=mesure.controleur;
  $('controleur-telemetrie').hidden=!b;
  if(!b)return;
  texteSiChange($('controleur-pas'),'Pas '+n(mesure.step)+' · simulation sur '+n(b.validation)+' tokens de validation');
  const sorties=b.validation-b.sorties.at(-1);
  htmlSiChange($('controleur-mesures'),tiles([
    ['Sorties anticipées',n(100*sorties/b.validation)+' %'],
    ['Accord sur ces sorties',sorties?n(100*(1-b.desaccords/sorties))+' %':'—'],
    ['Profondeur moyenne',n(b.profondeur)+' / '+b.sorties.length],
    ['Écart de BPB',b.delta_bpb==null?'—':(b.delta_bpb>0?'+':'')+b.delta_bpb.toFixed(5).replace('.',',')]
  ]));
  texteSiChange($('controleur-detail'),b.sorties.map((v,i)=>'E'+i+' · '+n(100*v/b.validation)+' %').join('   /   ')+
    ' — '+n(b.apprentissage)+' tokens de calibration. Un écart positif indique une perte de qualité sur cet échantillon.');
}
function afficherKernels(k,anticipation,copie,lots){
  $('run-kernels').hidden=!(k?.mesures?.length||Object.keys(k?.erreurs||{}).length);
  if(!k)return;
  const noms={lion4:'Lion INT4',routage:'Routage',experts:'Experts',rope:'RoPE',entropie:'Entropie',pages:'Cache KV'};
  const ops=(k.operations||[]).map(o=>(noms[o]||o)+(k.appels?.[o]?' × '+n(k.appels[o]):''));
  texteSiChange($('kernel-statut'),k.mode+' · '+(ops.join(', ')||'En attente du premier lot'));
  const ms=v=>Number(v).toFixed(3).replace('.',',')+' ms';
  const lignesMesures=(k.mesures||[]).map(v=>{
    const ref=v.ms.torch??v.ms['4'], actif=v.ms[v.choix];
    const gain=ref>0?n(100*(1-actif/ref))+' %':'—';
    return '<tr>'+[noms[v.operation],v.forme,v.choix==='torch'?'PyTorch':v.choix==='triton'?'Triton':v.choix+' blocs',ms(ref),ms(actif),gain].map(x=>'<td>'+esc(x)+'</td>').join('')+'</tr>';
  }).join('');
  const etages=Object.entries(k.etages_ms||{}).map(([i,v])=>['E'+i+' · dernier paquet',ms(v)]);
  if(copie!=null)etages.push(['Transfert de '+lots+' lot(s)',ms(copie)]);
  if(anticipation)etages.push(['Lots CUDA anticipés',anticipation]);
  const charges=Object.entries(k.charges||{}).map(([i,v])=>'<p class="hint">E'+esc(i)+' · premier routeur échantillonné · '+v.map((p,j)=>'E'+(j+1)+' '+n(p)+' %').join(' / ')+'</p>').join('');
  const erreurs=Object.entries(k.erreurs||{}).map(([o,v])=>'<p>'+esc(noms[o]||o)+' · repli PyTorch · '+esc(v)+'</p>').join('');
  htmlSiChange($('kernel-mesures'),'<div class="summary">'+tiles(etages)+'</div>'+charges+erreurs+(lignesMesures?
    '<p class="hint">Temps médians par opération en propagation avant. Lion inclut la copie de test et utilise quatre blocs comme référence. Le gain indique le temps économisé sur cette opération. Le débit global se lit en haut de page.</p><div class="kernel-scroll"><table><thead><tr><th>Opération</th><th>Forme</th><th>Choix</th><th>Référence</th><th>Retenu</th><th>Gain</th></tr></thead><tbody>'+lignesMesures+'</tbody></table></div>':
    '<p class="hint">Les comparaisons par opération sont disponibles en modes adaptatif et expérimental.</p>'));
}
let demandeGPU=null;
action('pilotage-appliquer',async()=>{
  const run_id=telemetrie.run.id;
  const reponse=await api('kernels',{run_id,mode:$('pilotage-mode').value});
  demandeGPU={run_id,...reponse};
  afficherPilotage(telemetrie.run);
});
function afficherPilotage(r){
  const p=r?.direct?.pilotage||r?.courant?.pilotage,t=langageModele;
  const section=$('pilotage-live'),choix=$('pilotage-mode');
  section.hidden=!p||(!p.possible&&!p.debit);
  if(section.hidden)return;
  const noms={standard:'PyTorch',adaptatif:t('Adaptatif','Adaptive'),optimise:t('Kernels fixes','Fixed kernels'),experimental:t('Expérimental','Experimental')};
  if(choix.dataset.run!==r.id||choix.lang!==document.documentElement.lang){
    const precedent=choix.dataset.run===r.id?choix.value:p.mode;
    choix.replaceChildren(...Object.entries(noms).map(([v,l])=>new Option(l,v)));
    choix.value=precedent;choix.dataset.run=r.id;choix.lang=document.documentElement.lang;
  }
  const attente=r.actif&&demandeGPU?.run_id===r.id&&demandeGPU.id!==p.id;
  texteSiChange($('pilotage-titre'),t('Calcul GPU actif · ','Active GPU mode · ')+noms[p.mode]);
  texteSiChange($('pilotage-label'),t('Mode du prochain paquet','Next packet mode'));
  texteSiChange($('pilotage-appliquer'),t('Changer sans arrêter','Switch while training'));
  $('pilotage-appliquer').disabled=choix.disabled=!r.actif||!p.possible||attente;
  texteSiChange($('pilotage-etat'),attente?t('En attente de la fin du paquet','Waiting for packet boundary'):
    p.erreur||p.demande!==p.mode?t('Mode indisponible, calcul maintenu','Unavailable, keeping current mode'):
    demandeGPU?.id===p.id&&p.id?t('Changement appliqué','Change applied'):'');
  const f=x=>x==null?'—':x.toLocaleString(document.documentElement.lang,{maximumFractionDigits:2});
  const valeurs=[[t('Débit médian','Median throughput'),f(p.debit)+' tok/s'],[t('Paquets mesurés','Measured packets'),String(p.nombre||0)]];
  if(p.reference)valeurs.push([t('Standard','Baseline'),f(p.reference)+' tok/s'],[t('Gain de débit','Throughput change'),f(p.gain)+' %'],
    [p.secondes_million<0?t('Surcoût / 1 M tokens','Extra time / 1M tokens'):t('Économie / 1 M tokens','Time saved / 1M tokens'),f(Math.abs(p.secondes_million))+' s']);
  htmlSiChange($('pilotage-mesures'),tiles(valeurs));
  texteSiChange($('pilotage-aide'),t(
    'Adaptatif chronomètre les variantes compatibles. Fixe privilégie les kernels spécialisés. Expérimental refait des essais. Un changement peut ralentir le premier paquet et modifier légèrement les arrondis. Le préchargement reste celui du lancement. ',
    'Adaptive times compatible variants. Fixed favors specialized kernels. Experimental repeats trials. Switching may slow the first packet and slightly change rounding. Prefetch settings stay unchanged. ')+
    t('Médiane de 3 à 20 paquets complets hors premier paquet et lecture. Pour comparer, mesure d’abord le mode standard, puis change de mode. Le temps par million est extrapolé. Les textes et les autres applications influencent le résultat.',
      'Median of 3 to 20 full packets excluding warm-up and data loading. Measure standard first, then switch. Time per million is extrapolated. Texts and other apps affect the result.')+
    (p.historique?t(' Référence issue du journal avant reprise.',' Baseline from the log before resuming.'):''));
}
function afficherRun(){
  const r=telemetrie?.run, m=telemetrie?.ressources;
  const sauvegarde=unifie.find(modele=>modele.id===r?.dossier);
  const panneau=$('couture-suivi'), bouton=panneau.querySelector('button'), trad=langageModele;
  const proposer=r?.ajout&&!r.actif&&r.statut==='Terminé'&&sauvegarde&&!obstacleCouture(sauvegarde);
  panneau.hidden=!proposer&&!r?.couture;
  bouton.hidden=!proposer;
  if(proposer){
    texteSiChange(panneau.querySelector('p'),trad('Nouvel étage enregistré. Pour l’accorder aux précédents, prépare une correction globale dans un nouveau dossier.','New stage saved. Align it with earlier stages in a new folder.'));
    texteSiChange(bouton,trad('Coudre les étages','Align all stages'));
    bouton.onclick=()=>{form.elements.mode.value='coudre';preparerCouture(sauvegarde.id);location.hash='train';allerEtape(1);pageConstruction(1);};
  }else if(r?.couture){
    const mesures=(r.historique||[]).map(x=>x.precision_experts?x.perte_temoin?.at(-1):x.validation_bpb??x.pertes_etages?.at(-1)).filter(Number.isFinite);
    const pages=r.historique?.some(x=>x.precision_experts);
    const unite=pages?' nats/token':' BPB';
    const avant=r.temoin_base, temoin=r.historique?.find(x=>x.perte_temoin)?.croissance?.temoin;
    const comparable=pages&&temoin&&avant?.temoin===temoin&&Number.isFinite(avant.dernier?.perte);
    if(comparable)mesures.unshift(avant.dernier.perte);
    const titre=comparable?trad('Témoin de la base au pas ','Base reference at step ')+n(avant.dernier.pas)+' · ':
      pages?trad('Base non comparable · première et dernière validations de cette passe · ','No matching baseline · first and latest validation this run · '):
      trad('Avant couture et dernière validation · ','Before alignment and latest validation · ');
    texteSiChange(panneau.querySelector('p'),trad('Couture globale · budget de ','Global alignment · budget of ')+n(r.budget_couture)+trad(' pas · ',' steps · ')+
      (mesures.length?titre+mesures[0].toFixed(4)+' → '+mesures.at(-1).toFixed(4)+unite+trad(' · plus bas = mieux',' · lower is better'):trad('En attente de validation','Waiting for validation')));
  }
  const identite=sauvegarde
    ? ' · Checkpoint sauvegardé · '+libelleModele(sauvegarde,catalog)+' · pas '+n(sauvegarde.pas)
    : '';
  texteSiChange($('run-state'),r?r.statut+' · '+r.dossier.split('/').at(-1)+identite:'Aucun run lancé dans cette session.');
  afficherContexteMachine();
  const live=r?.direct, t=live||r?.courant||{};
  const mesures=r?.courant;
  const progression=mesures?.progression;
  $('mesures-pages').hidden=mesures?.pic_gpu==null&&!progression;
  let contenuPages=mesures?.precision_experts?tiles([[trMateriel('Experts et Lion','Experts and Lion'),mesures.precision_experts.toUpperCase()],...(progression?.bits_kv!=null?[[trMateriel('Pages en RAM','Pages in RAM'),progression.bits_kv?'INT'+progression.bits_kv:trMateriel('Sans quantification','Unquantized')]]:[])]):'';
  if(mesures?.pic_gpu!=null) contenuPages+=tiles([['Pic alloué',gio(mesures.pic_gpu)],['Pic réservé par PyTorch',gio(mesures.reserve_gpu)],['Tranches relues en cache',n(mesures.cache_hits)],...(mesures.acceleration?[[trMateriel('Cache utilisé · plafond','Effective cache limit'),mesures.acceleration.cache_mio+' MiB'],[trMateriel('Lectures en cache','Cache hit rate'),n(100*mesures.cache_hits/Math.max(1,mesures.cache_hits+mesures.acceleration.manques))+' %'],[trMateriel('Copies BF16 gelées','Frozen BF16 copies'),gio(mesures.acceleration.bf16_octets||0)],
    [trMateriel('Réutilisations BF16','BF16 cache hits'),n(mesures.acceleration.bf16_hits||0)],
    [trMateriel('Projections groupées','Grouped projections'),mesures.acceleration.repli_groupe?'→ PyTorch':n(mesures.acceleration.groupes||0)],
    [trMateriel('Retours directs','Direct backward calls'),n(mesures.acceleration.retours||0)],
    ...(mesures.acceleration.essais_groupes||[]).map((v,i)=>[trMateriel('PyTorch / Triton · essai ','PyTorch / Triton · trial ')+(i+1)+(v.bf16?' BF16':' INT4')+(v.retenu?' · Triton':' · PyTorch'),n(v.reference_ms)+' / '+n(v.groupe_ms)+' ms']),
    [trMateriel('Décompressions Triton','Triton unpack calls'),mesures.acceleration.repli?'→ PyTorch':n(mesures.acceleration.fusion)]]:[]),[trMateriel('Experts en cache','Cached experts'),gio(mesures.cache_conserve_octets)],['RAM vers GPU',gio(mesures.octets_transmis)],['Dernier paquet',temps(mesures.secondes)],['Débit du paquet',n(mesures.tokens_paquet/mesures.secondes)+' tok/s'],[trMateriel('Témoin · dernier étage','Validation batch · last stage'),dernierRoutage.perte_temoin?.length?n(dernierRoutage.perte_temoin.at(-1))+' nats/token':n(mesures.perte_temoin?.at(-1))]]);
  if(mesures?.pic_gpu!=null&&mesures.acceleration){
    const p=mesures.acceleration,t=trMateriel,details=[];
    if(p.echantillon)details.push(t('Copie asynchrone moyenne','Mean async copy')+' '+n(p.copies_ms/p.echantillon)+' ms (n='+p.echantillon+')');
    for(const v of Object.values(p.calibration||{}))details.push('PyTorch '+n(v.reference_ms)+' ms / Triton '+n(v.fusion_ms)+' ms → '+(v.actif?'Triton':'PyTorch'));
    if(details.length)contenuPages+='<small>'+esc(details.join(' · '))+'</small>';
  }
  if(progression) contenuPages+=tiles([['Palier RoPE',n(progression.palier)+' / '+n(progression.cible)],['Position',n(progression.position)+' tokens'],['Parcours',n(progression.tour)+' / '+n(progression.tours)],['Segment',n(progression.segment)],['Documents terminés dans le lot',n(progression.documents_termines)],['Pic GPU',gio(mesures.pic_gpu)]]);
  htmlSiChange($('mesures-pages'),contenuPages);
  afficherPilotage(r);
  afficherKernels(t.kernels,live?.anticipation_cuda,live?.copie_cuda_ms,live?.lots_copie);
  $('run-direct').hidden=!live;
  if(live){
    const titre=live.lot?'En direct · '+live.activite:'Activité en direct';
    const activite=live.lot
      ? 'E'+live.etage+' · Lot '+live.lot+'/'+live.taille_paquet
      : live.activite+(live.etage!=null?' · E'+live.etage:'');
    const duree=!live.lot&&live.duree_activite>=2?' · '+temps(live.duree_activite):'';
    const etatDisque=live.ecriture?'En cours':live.secondes_disque!=null?temps(live.secondes_disque):'En attente';
    htmlSiChange($('run-direct'),tiles([[titre+duree,activite],
      ['Lots prêts en RAM',live.tampon==null?'Sans tampon':live.tampon+' / '+live.capacite],
      ['Attente cumulée',temps(live.attente+(live.activite==='Attente des données'?live.duree_activite:0))],
      ['Écriture du checkpoint',etatDisque],['Dernière copie CPU',temps(live.secondes_copie)]]));
  }
  afficherCourbes(r);
  htmlSiChange($('run-metrics'),tiles([[t.etage_actif>=0?'Pas global / fin de phase':'Pas global',t.step!=null?n(t.step)+' / '+n(t.objectif):'—'],
    ...(t.etage_actif>=0&&Number.isInteger(t.debut_phase)?[['Pas dans la phase',n(t.step-t.debut_phase)]]:[]),
    ...(t.etage_actif>=0?[['Étage actif','E'+t.etage_actif]]:[]),
    ...(Number.isFinite(t.lr_effectif)?[['LR appliqué',t.lr_effectif.toExponential(3)]]:[]),
    ['Débit',n(r?.vitesse)+' tok/s'],[t.etage_actif>=0?'Temps restant · étage':'Temps restant',temps(r?.actif?r.eta:null)],
    ['Coût actif',r?.cout==null?'—':n(r.cout)+' $'],...(principale()==='cpu'?[]:[['VRAM libre · maître',gio(m?.gpu?.find(g=>'cuda:'+g.index===principale())?.libre)]]),[m?.ram?.conteneur?'RAM libre · conteneur':'RAM libre',m?.ram?.libre==null?'—':n(m.ram.libre/2**30)+' / '+gio(m.ram.total)],['Disque libre',gio(m?.disque.libre)]]));
  $('stop').disabled=$('pause').disabled=!r?.actif || r.statut==='Sauvegarde en cours';
  const cible=cibleCourbes(r).modele;
  const dernier=r?.dossier?unifie.find(m=>m.id.replaceAll('\\','/')===r.dossier.replaceAll('\\','/')):
    [...unifie].sort((a,b)=>(b.modifie||0)-(a.modifie||0))[0];
  carteReprise('suite-accueil',dernier,r);
  carteReprise('suite-run',cible,r);
  $('refine').disabled=Boolean(r?.actif)||!cible||!!cible.int4;
  $('refine').title=cible?.int4?limiteINT4:'';
  texteSiChange($('journal'),(r?.journal||[]).join('\n'));
  $('worker-state').closest('section').hidden=!telemetrie?.workers?.length;
  htmlSiChange($('worker-state'),(telemetrie?.workers||[]).map(w=>'<div class="badge">'+esc('Étage '+(w.etage??'—')+' · '+w.statut+' · '+w.url+(w.pas!=null?' · pas '+n(w.pas):'')+(w.vram_libre!=null?' · '+gio(w.vram_libre)+' libres':''))+'</div>').join('')||'<span class="hint">Aucun worker renseigné.</span>');
}
let enCours=false, erreurTelemetrie=null;
async function poll(){
  if(enCours)return;enCours=true;

  try {
    telemetrie=await api('telemetrie?workers='+encodeURIComponent(form.elements.workers.value));
    if(telemetrie.run?.actif&&telemetrie.run.dossier&&$('source-courbes').value==='auto')
      sessionStorage.setItem('synchro-dernier-run',telemetrie.run.id);
    const signal=JSON.stringify([telemetrie.run?.id,telemetrie.run?.actif,telemetrie.run?.nb_saves]);
    if(signal!==derniereSynchro||!modeleSignature){await chargerModeles();derniereSynchro=signal;}
    if(telemetrie.run&&!telemetrie.run.actif&&sessionStorage.getItem('synchro-dernier-run')===telemetrie.run.id){
      sessionStorage.removeItem('synchro-dernier-run');
      if($('source-courbes').value==='auto')$('source-courbes').value='run';
    }
    const d=$('devices'), liste=telemetrie.ressources.gpu;
    const signature=JSON.stringify(liste.map(g=>[g.index,g.nom]));
    if(d.dataset.signature!==signature){const avant=d.value;d.dataset.signature=signature;d.innerHTML='<option value="cpu">CPU</option>'+liste.map(g=>'<option value="cuda:'+g.index+'">'+esc(g.nom)+'</option>').join('');d.value=!$('auto-materiel').checked&&[...d.options].some(o=>o.value===avant)?avant:appareilAuto(liste);}
    cartesAux(liste);estimer();afficherRun();planChat();
    if(erreurTelemetrie&&$('erreur').textContent===erreurTelemetrie)message('');
    erreurTelemetrie=null;
  }catch(e){
    if(document.activeElement!==form.elements.workers){
      erreurTelemetrie=e.message;
      message(e);
    }
  }finally{enCours=false;}
}

function ajoutMessage(role,contenu,stats){
  const art=document.createElement('article');art.className='chat-message '+role;
  art.innerHTML='<strong>'+esc(role==='user'?'Toi':role==='brut'?'Complétion':'Assistant')+'</strong><pre>'+esc(contenu)+'</pre>'+
    (stats?'<div class="hint">'+esc(n(stats.tokens)+' tokens · '+n(stats.vitesse)+' tok/s'+(stats.graine_generation!=null?' · Graine '+stats.graine_generation:'')+(stats.sorties?' · Sorties '+stats.sorties.map((v,i)=>'E'+i+' : '+v).join(', '):'')+(stats.experts.length?' · Dernière couche MoE '+stats.experts.map(x=>'E'+x.expert+' '+x.passages).join(', '):''))+'</div>':'');
  if(stats?.graine_generation!=null){
    const reprendre=document.createElement('button');
    reprendre.type='button';reprendre.className='subtle';reprendre.textContent='Réutiliser cette graine';
    reprendre.onclick=()=>{$('graine-generation').value=stats.graine_generation;$('graine-generation').focus();};
    art.append(reprendre);
  }
  if(stats?.collectif)jury.message(art,stats.collectif);
  if(stats?.appareil){
    const info=document.createElement('small');
    info.textContent=stats.repli?'Repli sur CPU · mémoire GPU insuffisante':stats.appareil;
    art.append(info);
  }
  if(stats?.performance){
    const p=stats.performance,info=document.createElement('p'),t=trMateriel;
    if(p.kv&&!p.kv_octets)info.textContent=t('Cache KV du modèle conservé. ','Using the model’s own KV cache. ');
    info.textContent+=[p.kv_octets?'KV '+n(p.kv_octets/2**20)+' MiB':'',p.repli?t('Brouillon incompatible · génération classique','Draft unavailable · regular decoding'):p.proposes!=null?t('Brouillon accepté ','Draft accepted ')+p.acceptes+'/'+p.proposes:''].filter(Boolean).join(' · ');
    if(info.textContent)art.append(info);
  }
  if(stats?.int4){
    const t=stats.int4,releve=document.createElement('p');
    releve.className='int4-releve';
    releve.textContent=(t.precision||'int4').toUpperCase()+' · pas '+n(t.pas)+(t.appareil==='cpu'?'':' · '+n(t.octets/2**20)+' Mio transférés · '+n(t.succes)+' réutilisations · '+n(t.cache/2**20)+' Mio en cache en fin de réponse');
    if(t.manques!=null){
      releve.textContent+=' · '+trMateriel('Chargement et réponse ','Load and reply ')+n(t.total_s)+' s · '+t.placement+' · '+trMateriel('Cache','Cache')+' '+n(100*t.succes/Math.max(1,t.succes+t.manques))+' % · '+trMateriel('Anticipations utiles / perdues ','Useful / wasted predictions ')+t.utiles+' / '+t.inutiles+' · Triton '+(t.repli?'→ PyTorch':t.fusion);
      if(t.changements)releve.textContent+=' · '+trMateriel('Chargements d’étages ','Stage loads ')+t.changements+' · '+gio(t.octets_communs);
      if(t.echantillon)releve.textContent+=' · '+trMateriel('Copie asynchrone moyenne','Mean async copy')+' '+n(t.copies_ms/t.echantillon)+' ms (n='+t.echantillon+')';
      for(const [shape,v] of Object.entries(t.calibration))releve.textContent+=' · '+shape+' PyTorch '+n(v.reference_ms)+' ms / Triton '+n(v.fusion_ms)+' ms → '+(v.actif?'Triton':'PyTorch');
    }
    art.append(releve);
  }
  $('conversation').append(art);$('conversation').scrollTop=$('conversation').scrollHeight;
}
function imageDisponible(){
  const visible=catalog.some(m=>m.id===$('models').value&&m.config.vision);
  $('champ-image').hidden=!visible;
  if(!visible)$('chat-image').value='';
}
function encoderImage(){
  const fichier=$('chat-image').files[0];
  if(!fichier||$('champ-image').hidden)return null;
  if(fichier.size>8_000_000)throw new Error('Choisis une image de moins de 8 Mo.');
  return new Promise((ok,ko)=>{const reader=new FileReader();reader.onload=()=>ok(reader.result.split(',')[1]);reader.onerror=()=>ko(new Error('Lecture de l’image impossible.'));reader.readAsDataURL(fichier);});
}
$('chat-reset').onclick=()=>{conversation=[];$('conversation').replaceChildren();$('chat-image').value='';};
$('models').onchange=()=>{capacitesActives();actualiserConnexionApi();actualiserControleur();$('chat-reset').click();imageDisponible();if(location.hash==='#hf')planifierFiche();if(location.hash==='#run')afficherRun();};
function bilanControleur(b){
  if(!b)return $('politique-sortie').value==='auto'?'Aucun contrôleur disponible. Tous les étages seront utilisés.':'Calibre le contrôleur avant de générer.';
  const tot=b.validation-b.sorties.at(-1);
  return (b.automatique?'Contrôleur intégré · ':'Calibration manuelle · ')+n(b.apprentissage)+' tokens d’apprentissage · '+n(b.validation)+' de validation. '+
    n(tot)+' sorties anticipées, dont '+n(b.desaccords)+' désaccords avec le dernier étage. '+
    b.sorties.map((v,i)=>'E'+i+' · '+n(v)).join(' / ');
}
async function actualiserControleur(){
  const modele=$('models').value, info=$('controleur-bilan');
  if(pageActive()?.config.etages<3){info.textContent='Sortie complète · le contrôleur exige au moins trois étages.';return;}
  if(!['auto','appris'].includes($('politique-sortie').value))return;
  info.textContent=modele?'Lecture du contrôleur…':'Choisis un checkpoint.';
  if(!modele)return;
  try {
    const r=await api('controleur?modele='+encodeURIComponent(modele));
    if(modele===$('models').value)info.textContent=bilanControleur(r.bilan);
  } catch(e){info.textContent=e.message;}
}
action('controleur-entrainer',async()=>{
  const modele=pageActive()?.id||modeleActif(), texte=$('controleur-texte').value;
  if(!texte.trim())throw new Error('Ajoute un texte de calibration.');
  const job=await api('controleur',{modele,texte});
  const info=$('controleur-bilan');
  try {
    const bilan=await suivreJob(job.id,j=>{
      if(modele===$('models').value)info.textContent=j.progression||j.etat;
    });
    if(pageActive(modele))await chargerModeles();
    if(modele===$('models').value)info.textContent=bilanControleur(bilan);
  } catch(e){if(modele===$('models').value)info.textContent=e.message;throw e;}
});
function afficherCriteresSortie(){
  const mode=$('politique-sortie').value;
  $('sortie-active').textContent=' · '+$('politique-sortie').selectedOptions[0].textContent;
  jury.chat(mode);
  $('controleur-panel').hidden=!['auto','appris'].includes(mode);
  $('calibration-manuelle').hidden=mode!=='appris';
  $('seuil-manuel').hidden=$('seuil-sortie').disabled=mode!=='manuel';
  texteSiChange($('impact-sortie'),{
    auto:'Utilise le contrôleur disponible, sinon tous les étages. Une sortie précoce peut modifier la réponse et ne garantit pas un gain de vitesse.',
    vote:'Combine les probabilités des étages avec des poids fixes. Fonctionne sans calibration dès deux étages.',
    contextuel:'Tous les étages sont consultés. Chaque candidat interroge leurs analyses pour ajuster son score avant le vote. Calibre les deux arbitres dans les réglages ci-dessus.',
    arbitre:'Le poids de chaque étage varie selon la confiance, l’entropie et les désaccords. Le modèle peut encore se tromper à l’unanimité.',
    adaptatif:'Dès E1, un estimateur apprend si poursuivre améliorerait la précision du vote face au vrai token. Augmenter le seuil favorise les sorties précoces. Les étages sautés peuvent devoir rattraper le contexte plus tard.',
    complet:'Chaque token traverse tous les étages. Utilise ce mode comme référence pour comparer qualité et débit.',
    appris:'Utilise le contrôleur du checkpoint ou adapte-le à tes propres exemples.',
    manuel:'Ignore le contrôleur appris. Abaisser le seuil permet de sortir plus tôt, au risque de changer la prédiction.'
  }[mode]);
  const actif = mode==='manuel' && +$('seuil-sortie').value > 0;
  $('criteres-sortie').hidden = !actif;
  $('entropie-sortie').disabled = !actif;
}
$('politique-sortie').onchange=()=>{afficherCriteresSortie();actualiserControleur();};

$('seuil-sortie').oninput = afficherCriteresSortie;
afficherCriteresSortie();
$('chat-form').onsubmit=async ev=>{
  ev.preventDefault();message('');
  const b=$('envoyer'), prompt=$('prompt').value, brut=$('chat-mode').value==='brut';
  if(!prompt.trim())return;
  b.disabled=true;
  try {
    if(!$('seuil-sortie').reportValidity())return;
    const controleur_appris=$('politique-sortie').value==='appris';
    if(controleur_appris && !contexteHote.controleur_appris)throw new Error('Redémarre Studio pour activer le contrôleur appris.');
    const sortie_auto=$('politique-sortie').value==='auto';
    const seuil_sortie = $('politique-sortie').value==='manuel' ? +$('seuil-sortie').value : 0;
    const stabilite = seuil_sortie > 0 && $('stabilite-sortie').checked;
    const plafond = $('entropie-sortie');
    if(seuil_sortie && !plafond.reportValidity())return;
    const entropie_max = seuil_sortie && plafond.value !== '' ? plafond.valueAsNumber : null;
    if(seuil_sortie)verifierVersionStudio();
    if((stabilite || entropie_max !== null) && !contexteHote.sortie_multicritere)
      throw new Error('Redémarre Studio après le run pour utiliser la stabilité et l’entropie.');
    const page=pageActive(),id=page?.id||modeleActif();
    const plan=planChat();
    if(!contexteHote.chat_memoire&&!page&&plan.appareil!=='cpu')throw new Error('Redémarre Studio pour choisir le GPU sur ce modèle.');
    const options={appareil:plan.appareil,repli_cpu:plan.automatique};
    if(jury.actif($('politique-sortie').value))options.collectif=jury.generation();
    if(page){
      if(!contexteHote.inference_int4)throw new Error('Redémarre le serveur Studio pour activer la génération INT4.');
      if(!$('int4-groupe').checkValidity()||!$('int4-cache').checkValidity()){
        $('chat-performance').open=true;
        $('int4-groupe').reportValidity()&&$('int4-cache').reportValidity();return;
      }
      Object.assign(options,{appareil_int4:plan.appareil,cache_int4:plan.cache,groupe_int4:plan.groupe,anticiper_int4:plan.anticiper});
    }
    $('chat-etat').textContent='Génération sur '+plan.appareil+'…';
    const champ=$('graine-generation');
    if(!champ.reportValidity())return;
    if(contexteHote.melange_v2)options.graine_generation=champ.value===''?null:champ.valueAsNumber;
    if(!$('speculation').reportValidity())return;
    ajoutMessage('user',prompt);
    Object.assign(options,{kv_dynamique:$('kv-dynamique').checked,speculation:+$('speculation').value,
      etages_dynamiques:$('etages-dynamiques').checked,placement_auto:$('placement-auto').checked,favoris:$('favoris').checked,prediction:$('prediction').checked,projection:$('projection-int4').value});
    const payload={...options,modele:id,prompt,brut,historique:brut?[]:conversation,temperature:+$('temperature').value,top_p:+$('top-p').value,controleur_appris,sortie_auto,seuil_sortie,stabilite,entropie_max,repetition_penalty:+$('penalty').value,maximum:+$('max-tokens').value,image:await encoderImage()};
    const result=await api('generation',payload);
    if($('models').value!==id)return;
    ajoutMessage(brut?'brut':'assistant',result.texte,result);
    if(!brut&&result.texte.trim()&&conversation.some(tour=>tour.role==='assistant'&&tour.content.trim()===result.texte.trim())){
      const card=$('conversation').lastElementChild;
      const note=document.createElement('p');
      note.textContent='Réponse déjà donnée dans ce fil. Le modèle peut imiter ses réponses précédentes. Compare la même question sans historique pour isoler cet effet.';
      card.append(note);
      if(!payload.image&&result.graine_generation!=null){
        const retry=document.createElement('button');
        retry.type='button';retry.className='subtle';retry.textContent='Comparer sans historique · même graine';
        const clean={...payload,historique:[],graine_generation:result.graine_generation};
        retry.onclick=async()=>{
          retry.disabled=true;
          try{
            const other=await api('generation',clean);
            if(!card.isConnected)return;
            const answer=document.createElement('pre');
            answer.setAttribute('translate','no');answer.textContent=other.texte;
            retry.replaceWith(answer);
            note.textContent='Réponse sans historique, hors du fil de discussion';
          }catch(e){message(e);retry.disabled=false;}
        };
        card.append(retry);
      }
      $('conversation').scrollTop=$('conversation').scrollHeight;
    }
    if(!brut){conversation.push({role:'user',content:prompt},{role:'assistant',content:result.texte});conversation=conversation.slice(-60);}
    $('prompt').value='';
  } catch(e){message(e);}finally{b.disabled=false;$('chat-etat').textContent='';}
};
async function suivreJob(id, mettre){
  for(;;){
    const j=await api('jobs/'+id);mettre(j);
    if(j.etat==='Erreur')throw new Error(j.erreur);
    if(j.etat==='Annulé')throw new DOMException('Envoi annulé.', 'AbortError');
    if(j.etat==='Terminé')return j.resultat;
    await new Promise(resolve=>setTimeout(resolve,1500));
  }
}
$('corpus-sft-profil').onchange=()=>{
  const profil=$('corpus-sft-profil').value;
  $('corpus-sft-methode').textContent=profil.endsWith('-raisonnement')&&profil!=='fr-raisonnement'
    ? 'Combine les dialogues courts '+(profil==='fr-code-raisonnement'?'et des fonctions Python ':'')+'avec autant de problèmes résolus. Utilise le dossier choisi ou le corpus de dialogues local.'
    : profil==='fr-raisonnement'
    ? 'Génère localement 1 500 problèmes avec solutions calculées et 150 exemples de validation reformulés. Les exercices portent sur les stocks, les horaires et les relations d’ordre.'
    : profil==='fr-texte'
    ? 'Sélectionne les échanges courts en français dans le dossier train/validation choisi ou le dernier corpus préparé. Filtre les blocs de code et les demandes de programmation.'
    : profil==='fr-court'
    ? 'Filtre le dossier train/validation sélectionné, ou le dernier corpus préparé. La sélection privilégie les réponses courtes en français et les fonctions Python simples.'
    : 'Les instructions FR et les exercices de code sont filtrés, dédoublonnés et répartis entre train et validation.';
};
action('preparer-sft',async()=>{
  const etat=$('corpus-sft-etat');
  etat.hidden=false;
  etat.textContent='Préparation du corpus…';
  try {
    if(['fr-code-raisonnement','fr-texte-raisonnement'].includes($('corpus-sft-profil').value)&&!contexteHote.objectifs_multiples)
      throw new Error('Relance Studio après le run actuel pour charger les profils combinés.');
    if($('corpus-sft-profil').value==='fr-raisonnement'&&!contexteHote.parcours_sft)
      throw new Error('Relance Studio après le run actuel pour charger le générateur de raisonnement.');
    const q=new URLSearchParams({profil:$('corpus-sft-profil').value,source:config().data});
    $('corpus-sft-selection').hidden=true;
    const job=await api('corpus/sft?'+q,{});
    const bilan=await suivreJob(job.id,j=>texteSiChange(etat,j.progression||j.etat));
    source('data');
    form.elements.data.value=bilan.dossier;
    etat.textContent=n(bilan.train)+' exemples d’entraînement · '+n(bilan.validation)+' de validation';
    $('corpus-sft-selection').hidden=false;
    $('corpus-sft-selection-methode').textContent=bilan.selection+' Sources · '+bilan.sources.join(' · ');
    $('corpus-sft-composition').innerHTML=Object.entries(bilan.composition)
      .map(([nom,total])=>'<li>'+esc(nom)+' · '+n(total)+'</li>').join('');
    $('corpus-sft-apercu').innerHTML=bilan.apercu.map(({question,reponse})=>
      '<details><summary>'+esc(question)+'</summary><pre class="log">'+esc(reponse)+'</pre></details>').join('');
    estimer();
  } catch(e) {
    etat.textContent='Échec de la préparation du corpus.';
    throw e;
  }
});
const auditVue = {domaine:'general', catalogue:null, modele:null, rapport:null, requete:0};
const auditProfil = ()=>$('audit-profil').value;
const auditScore = m=>m.profils[auditProfil()]?.domaines[auditVue.domaine];
const auditCout = v=>v==null?'—':(v>0&&v<.01?v.toExponential(2):n(v))+' $';
const auditCompact = new Intl.NumberFormat('fr-FR',{notation:'compact',maximumFractionDigits:1});

async function chargerAudits(){
  auditVue.catalogue=await api('audits');
  afficherAudits();
}

function afficherAudits(){
  if(!auditVue.catalogue)return;
  const {domaines,modeles,poids}=auditVue.catalogue;
  htmlSiChange($('audit-domaines'),Object.entries(domaines).map(([id,titre])=>
    '<button type="button" data-domaine="'+esc(id)+'" aria-pressed="'+(auditVue.domaine===id)+'">'+esc(titre)+'</button>').join(''));
  const evalues=modeles.filter(auditScore);
  const meilleur=evalues.filter(m=>m.vram_estimee!=null&&m.vram_estimee<=12*2**30)
    .sort((a,b)=>auditScore(b).score-auditScore(a).score||a.vram_estimee-b.vram_estimee)[0];
  const tri=$('audit-tri').value;
  const desc=tri==='score'||tri==='tokens_seconde';
  const valeur=m=>tri==='vram'?m.vram_estimee:auditScore(m)[tri];
  evalues.sort((a,b)=>(valeur(a)??(desc?-Infinity:Infinity))-(valeur(b)??(desc?-Infinity:Infinity))||auditScore(b).score-auditScore(a).score);
  const lignes=evalues.map(m=>{
    const d=auditScore(m);
    return '<div class="audit-ligne"><button type="button" data-audit-modele="'+esc(m.id)+'" aria-pressed="'+(m.id===auditVue.modele)+'">'+
      esc((meilleur===m?'★ ':'')+m.nom)+' <small>'+esc(typeCourt(m))+'</small></button>'+
      '<div class="audit-barre"><div class="meter" aria-hidden="true"><div style="width:'+d.score+'%"></div></div><strong>'+n(d.score)+' / 100</strong></div>'+
      '<span>'+n(d.secondes_tache)+' s/tâche · '+n(d.tokens_seconde)+' tok/s</span>'+
      '<span>'+esc(gio(m.vram_estimee))+' VRAM est. · '+esc(auditCout(d.cout_tache))+' / tâche</span></div>';
  });
  const manquants=modeles.filter(m=>!auditScore(m));
  if(manquants.length)lignes.push('<details><summary>'+manquants.length+' checkpoint(s) sans résultat pour ce protocole</summary><ul>'+
    manquants.map(m=>'<li>'+esc(m.nom)+' · '+esc(typeCourt(m))+'</li>').join('')+'</ul></details>');
  htmlSiChange($('audit-classement'),lignes.join('')||'<p class="hint">Aucun checkpoint disponible.</p>');
  const methode=auditVue.domaine==='general'
    ? 'Pondération · '+Object.entries(poids).map(([k,v])=>domaines[k]+' '+v+' %').join(' · ')
    : auditVue.domaine==='sciences'
      ? 'Les échecs incluent les erreurs factuelles, les abstentions et les réponses hors format.'
      : 'Le score mesure le respect des critères de la suite locale.';
  texteSiChange($('audit-methodologie'),methode+
    ' Les durées sont mesurées sur CPU. La VRAM estimée comprend les poids FP32, le cache KV et 1 Gio de marge. Le coût indicatif applique le tarif saisi lors de l’audit.');
  dessinerAudit(evalues,meilleur);
  afficherDetailAudit();
}

function dessinerAudit(modeles, meilleur){
  const date=$('audit-axe').value==='date';
  const valeur=m=>date?(m.date==null?NaN:Date.parse(m.date.replace('_','T').replace(/T(\d\d)-(\d\d)-(\d\d)/,'T$1:$2:$3'))):m.tokens??NaN;
  const points=modeles.map(m=>({m,abscisse:valeur(m)})).filter(p=>Number.isFinite(p.abscisse));
  const absentes=modeles.length-points.length;
  const svg=$('audit-carte');
  svg.hidden=!points.length;
  texteSiChange($('audit-carte-note'),points.length?
    (date?'Date issue du nom du run.':'Le compteur provient du checkpoint. Pour un SFT, il peut couvrir la phase d’adaptation seule.')+
    (absentes?' '+absentes+' modèle(s) sans abscisse renseignée.':''):'Aucun résultat avec cette abscisse.');
  if(!points.length){htmlSiChange(svg,'');return;}
  const debut=Math.min(...points.map(p=>p.abscisse)), fin=Math.max(...points.map(p=>p.abscisse));
  const x=v=>debut===fin?400:60+660*(v-debut)/(fin-debut);
  const y=v=>234-2.08*v;
  const formater=v=>date?new Date(v).toLocaleDateString('fr-FR'):auditCompact.format(v);
  const traces=[0,25,50,75,100].map(v=>'<line x1="60" x2="720" y1="'+y(v)+'" y2="'+y(v)+'"/><text x="48" y="'+(y(v)+4)+'" text-anchor="end">'+v+'</text>');
  for(const v of (debut===fin?[debut]:[debut,(debut+fin)/2,fin])){
    const align=v===debut&&debut!==fin?'start':v===fin&&debut!==fin?'end':'middle';
    traces.push('<text x="'+x(v)+'" y="260" text-anchor="'+align+'">'+esc(formater(v))+'</text>');
  }
  for(const {m,abscisse} of [...points].reverse()){
    const sft=typeCourt(m)==='SFT', score=auditScore(m).score;
    const label=m.nom+' · '+typeCourt(m)+' · '+formater(abscisse)+' · '+n(score)+' / 100'+(m===meilleur?' · meilleur modèle estimé compatible 12 Gio':'');
    traces.push('<g transform="translate('+x(abscisse)+' '+y(score)+')" class="audit-point '+(sft?'audit-sft':'')+
      '" tabindex="0" role="button" data-audit-modele="'+esc(m.id)+'" aria-label="'+esc(label)+'"><title>'+esc(label)+'</title>'+
      (m===meilleur?'<circle class="audit-halo" r="13"/>':'')+
      (sft?'<path d="M 0 -7 L 7 0 L 0 7 L -7 0 Z"/>':'<circle r="6"/>')+'</g>');
  }
  htmlSiChange(svg,traces.join(''));
}

function afficherDetailAudit(){
  const m=auditVue.catalogue?.modeles.find(m=>m.id===auditVue.modele);
  const r=auditVue.rapport, d=r?.domaines[auditVue.domaine];
  $('audit-detail').hidden=!m||!d;
  if(!m||!d)return;
  texteSiChange($('audit-detail-titre'),m.nom+' · '+auditVue.catalogue.domaines[auditVue.domaine]);
  htmlSiChange($('audit-scores'),tiles([['Réussite',n(d.score)+' / 100'],['Réponses',n(d.taches)],
    ['Temps',n(d.secondes_tache)+' s/tâche'],['Débit',n(d.tokens_seconde)+' tok/s'],
    ...(d.taux_echec!=null?[['Taux d’échec',n(d.taux_echec)+' %']]:[]),
    ...(d.scores_graines?[['Stabilité par graine',Object.entries(d.scores_graines).map(([g,s])=>g+' → '+n(s)).join(' · ')],
      ['IC 95 % indicatif',d.intervalle95?d.intervalle95.map(n).join(' à ')+' · bootstrap sur graines':'Disponible en audit Complet']]:[])]));
  htmlSiChange($('audit-exemples'),r.exemples.filter(e=>auditVue.domaine==='general'||e.domaine===auditVue.domaine).map(e=>
    '<details class="panel example"><summary>'+esc((e.correct?'✓':'×')+' '+e.prompt+' · graine '+e.graine)+
    '</summary><pre class="log">'+esc(e.texte||'(réponse vide)')+'</pre><p class="hint">'+
    esc('Critère '+e.controle+' · '+JSON.stringify(e.attendu))+'</p></details>').join(''));
}

async function choisirAudit(id){
  auditVue.modele=id;
  auditVue.rapport=null;
  const requete=++auditVue.requete;
  afficherAudits();
  if(!auditVue.catalogue?.modeles.some(m=>m.id===id&&m.profils[auditProfil()]))return;
  const q=new URLSearchParams({modele:id,profil:auditProfil()});
  const rapport=await api('audit/detail?'+q);
  if(requete!==auditVue.requete)return;
  auditVue.rapport=rapport;
  afficherDetailAudit();
}

$('audit-domaines').onclick=e=>{
  const bouton=e.target.closest('[data-domaine]');
  if(!bouton)return;
  auditVue.domaine=bouton.dataset.domaine;
  afficherAudits();
  $('audit-domaines').querySelector('[aria-pressed="true"]')?.focus();
};
function ouvrirAudit(e){
  const bouton=e.target.closest('[data-audit-modele]');
  if(bouton)choisirAudit(bouton.dataset.auditModele).catch(message);
}
$('audit-classement').onclick=$('audit-carte').onclick=ouvrirAudit;
$('audit-carte').onkeydown=e=>{
  if(e.key==='Enter'||e.key===' '){e.preventDefault();ouvrirAudit(e);}
};
$('audit-tri').onchange=$('audit-axe').onchange=afficherAudits;
$('audit-profil').onchange=()=>choisirAudit(auditVue.modele).catch(message);
async function lancerAudit(profil){
  const modele=modeleActif(), tarif=$('audit-tarif');
  if(!tarif.reportValidity())return;
  const boutons=[$('auditer-express'),$('auditer-complet')];
  boutons.forEach(b=>b.disabled=true);
  try{
    texteSiChange($('audit-state'),'Mise en file de l’audit…');
    const job=await api('audit',{modele,profil,tarif_horaire:tarif.value===''?null:Number(tarif.value)});
    await suivreJob(job.id,j=>texteSiChange($('audit-state'),[j.etat,j.progression].filter(Boolean).join(' · ')));
    $('audit-profil').value=profil;
    await chargerAudits();
    await choisirAudit(modele);
  }catch(e){texteSiChange($('audit-state'),e.message);throw e;}
  finally{boutons.forEach(b=>b.disabled=false);}
}
action('auditer-express',()=>lancerAudit('express'));
action('auditer-complet',()=>lancerAudit('complet'));
function planifierFiche(){
  const version=++ficheSequence;clearTimeout(ficheTimer);
  if(pageActive()){$('card').textContent=limiteINT4;return;}
  ficheTimer=setTimeout(async()=>{
    if(!$('models').value){$('card').textContent='Sélectionne un checkpoint.';return;}
    $('card').textContent='Lecture des métadonnées…';
    try{const r=await api('hf/fiche',{modele:modeleActif(),repo_id:$('repo-id').value,quantification:$('gguf-quant').value,format:$('hf-format').value});if(version===ficheSequence)$('card').textContent=r.markdown;}
    catch(e){if(version===ficheSequence)$('card').textContent=e.message;}
  },280);
}
$('repo-id').oninput=planifierFiche;
$('hf-format').onchange=()=>{
  $('hf-precision').hidden=$('hf-format').value!=='gguf';
  planifierFiche();
};
$('hf-config-token').onclick=()=>$('hf-acces').click();
async function lancerSpace(actionSpace){
  const t=trMateriel, out=$('space-status');
  const controls=[...$('space-panel').querySelectorAll('input,select,button')];
  for(const field of controls)if(!field.reportValidity())return;
  const repo_id=$('repo-id').value.trim(),space_id=$('space-id').value.trim();
  if(![repo_id,space_id].every(id=>/^[\w.-]+\/[\w.-]+$/.test(id))){
    out.textContent=t('Indique les deux adresses au format compte/nom.','Enter both IDs in owner/name format.');return;
  }
  const opts={repo_id,space_id,modele:modeleActif(),actualiser:$('space-action').value==='update',
    public:$('space-access').value==='public',mode:$('space-mode').value,maximum:+$('space-length').value,
    temperature:+$('space-temp').value,top_p:+$('space-top').value};
  const phases={download:t('Lecture des poids publics…','Loading public weights…'),
    compare:t('Comparaison avec le checkpoint…','Comparing with checkpoint…'),
    space:t('Envoi du code de la démo…','Uploading demo code…')};
  controls.forEach(b=>b.disabled=true);
  out.textContent=phases.download;
  try{
    const j=await api('hf/space/'+actionSpace,opts);
    const r=await suivreJob(j.id,x=>{out.textContent=phases[x.phase]||phases.download;});
    out.textContent=r.tensors+t(' tenseurs vérifiés · 3 prédictions identiques. ',' tensors checked · 3 matching predictions. ');
    if(r.space){
      const a=document.createElement('a');
      a.href='https://huggingface.co/spaces/'+r.space;a.target='_blank';a.rel='noopener noreferrer';
      a.textContent=t('Suivre le déploiement sur Spaces ↗','Track deployment on Spaces ↗');out.append(a);
    }
  }catch(e){out.textContent=e.message;}
  finally{controls.forEach(b=>b.disabled=false);}
}
action('space-test',()=>lancerSpace('test'));
action('space-publish',()=>lancerSpace('publish'));
action('hf-publish',async()=>{
  const t=trMateriel, out=$('hf-publish-status'), repo_id=$('repo-id').value.trim();
  const format=$('hf-format').value==='bf16'?'bf16':$('gguf-quant').value;
  const modele=pageActive()?.id||modeleActif(), publicHub=$('hf-visibility').value==='public';
  if(!modele||!new RegExp('^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$').test(repo_id)){
    out.textContent=t('Sélectionne un modèle et indique compte/nom-du-modèle.','Select a model and enter owner/model-name.');return;
  }
  const phases={prepare:t('Préparation','Preparing'),create:t('Création du dépôt privé','Creating private repository'),
    upload:t('Envoi des fichiers','Uploading files'),verify:t('Vérification','Verifying files'),public:t('Mise en public','Making public')};
  const prefix=repo_id+' · '+format+' · ';
  out.textContent=prefix+phases.prepare;
  try{
    const job=await api('hf/publier',{modele,repo_id,format,public:publicHub});
    const r=await suivreJob(job.id,j=>{out.textContent=prefix+(phases[j.phase]||phases.prepare);});
    const a=document.createElement('a');
    a.href='https://huggingface.co/'+r.repo_id;a.target='_blank';a.rel='noopener noreferrer';
    a.textContent=r.repo_id+' ↗';
    out.replaceChildren(r.public?t('Modèle public · ','Public model · '):t('Modèle privé · ','Private model · '),a);
  }catch(e){out.removeAttribute('translate');out.replaceChildren(document.createTextNode(prefix),Object.assign(document.createElement('span'),{textContent:e.message}));}
});
function apercuExport(format){
  if(pageActive())return;
  $('hf-format').value=format;
  $('hf-format').onchange();
}
$('gguf-quant').onchange=()=>apercuExport('gguf');
action('exporter',async()=>{
  apercuExport('bf16');
  const job=await api('hf/export',{modele:modeleActif(),repo_id:$('repo-id').value});
  const r=await suivreJob(job.id,j=>texteSiChange($('hf-state'),j.etat+' · '+(j.progression||'')));
  $('hf-state').textContent=r.dossier+' · '+r.poids+' · '+Object.keys(r.fichiers).length+' fichiers publics contrôlés (SHA-256).';
});

action('exporter-gguf',async()=>{
  apercuExport('gguf');
  const etat=$('gguf-state'), fichiers=$('gguf-fichiers');
  fichiers.replaceChildren();
  etat.textContent='Préparation de l’export…';
  try {
    const job=await api('hf/gguf',{modele:pageActive()?.id||modeleActif(),quantification:$('gguf-quant').value,repo_id:$('repo-id').value});
    const resultat=await suivreJob(job.id,j=>texteSiChange(etat,j.etat+' · '+(j.progression||'')));
    etat.textContent='Fichiers prêts · '+resultat.dossier;
    for(const nom of Object.keys(resultat.fichiers)){
      const lien=document.createElement('a');
      lien.className='button subtle';
      lien.href='/api/jobs/'+job.id+'/fichiers/'+encodeURIComponent(nom);
      lien.download=nom;
      lien.textContent=nom.endsWith('.gguf')?'Télécharger le GGUF · '+gio(resultat.fichiers[nom]):nom;
      fichiers.append(lien);
    }
  } catch(e) {
    etat.textContent='L’export a échoué.';
    throw e;
  }
});

function afficherContexteMachine(){
  const label=contexteHote.distant?"À distance · "+(contexteHote.hote||"Studio"):"Station locale";
  texteSiChange($('machine-contexte'),label);
  texteSiChange($('rail-state'),label);
  document.body.classList.toggle('contexte-distant',contexteHote.distant);
}

// Le parcours partage le formulaire et les calculs du simulateur.
const etapesPlan=['Objectif','Modèle','Données','Budget','Bilan'];
const ordrePlan=[0,1,2,3,4];
const titresPlan=['Que doit savoir faire le modèle ?','Choisir le modèle de départ','Définir les exemples à apprendre','Dimensionner l’entraînement','Vérifier avant de lancer'];
const buts={
  texte:{titre:'Écrire en français',detail:'Compléter et reformuler des textes',domaine:'francais',profil:'fr-texte',
    socle:'Expose le modèle à des textes français variés. Garde des documents entiers à part pour mesurer la prédiction du texte.',
    sft:'Prépare des paires consigne–réponse de correction et de reformulation. Vérifie que le sens, les noms et les chiffres restent fidèles.',
    test:'Sur 30 textes inédits, compte les reformulations qui préservent les faits et respectent la longueur demandée.'},
  dialogue:{titre:'Suivre des consignes',detail:'Répondre et tenir une conversation',domaine:'agents',profil:'fr-texte',
    socle:'Vérifie que la base complète des phrases cohérentes et comprend le vocabulaire des demandes.',
    sft:'Montre le ton, les formats et les limites attendus. Pour les relances, inclus des dialogues à plusieurs tours avec un contexte utile.',
    test:'Sur 30 demandes inédites, mesure le respect du format et la pertinence. Ajoute des relances qui changent une contrainte.'},
  raisonnement:{titre:'Raisonner',detail:'Combiner des indices et vérifier un résultat',domaine:'raisonnement',profil:'fr-raisonnement',
    socle:'Vérifie les prérequis séparément, par exemple lire un horaire et additionner des minutes. En pré-entraînement, le mélange proposé ajoute des problèmes résolus en anglais au texte français.',
    sft:'Commence par une opération, puis combine deux contraintes. Alterne réponse courte et justification vérifiable. Varie les nombres, l’ordre des indices et les formulations.',
    test:'Réserve 30 problèmes inédits dont 10 avec une structure absente du corpus. Compare le nombre de résultats exacts, puis change une donnée et vérifie que la réponse suit.'},
  python:{titre:'Programmer',detail:'Écrire des fonctions Python',domaine:'code',profil:'fr-code',
    socle:'Utilise du code et sa documentation. Sépare les dépôts d’apprentissage et de test pour limiter les doublons.',
    sft:'Associe les demandes à des fonctions correctes. Inclus les entrées vides, les limites et les erreurs prévues.',
    test:'Sur 30 exercices inédits, compte les fonctions qui passent tous les tests dans un environnement isolé. L’audit intégré vérifie seulement la structure du code.'}
};
const objectifs=new Set(['texte']);
let pagePlan=0, mesuresPlan=null, versionPlan=0;
$('parcours').innerHTML=ordrePlan.map((i,rang)=>'<button type="button" data-page="'+i+'"><span>'+(rang+1)+'</span>'+etapesPlan[i]+'</button>').join('');
$('objectifs').innerHTML=Object.entries(buts).map(([id,v])=>'<button data-but="'+id+'"><b>'+v.titre+'</b><small>'+v.detail+'</small></button>').join('');
function objectifsPlan(){
  const choix=Object.keys(buts).filter(k=>objectifs.has(k));
  const code=objectifs.has('python'), raisonnement=objectifs.has('raisonnement');
  const domaines=choix.flatMap(k=>k==='raisonnement'?['raisonnement','maths']:[buts[k].domaine]);
  const profil=choix.length===1?buts[choix[0]].profil:
    raisonnement?(code?'fr-code-raisonnement':'fr-texte-raisonnement'):code?'fr-code':'fr-texte';
  const conseil=cle=>choix.map(k=>buts[k][cle]).join(' ');
  return {titre:choix.map(k=>buts[k].titre).join(' · '),profil,domaines,
    socle:conseil('socle'),sft:conseil('sft'),test:conseil('test')};
}
function melangeConseille(){
  if(dossierChoisi)return;
  const code=objectifs.has('python'), raisonnement=objectifs.has('raisonnement');
  orientationCorpus.value=code&&raisonnement?'mixte':raisonnement?'raisonnement':
    code?(objectifs.size>1?'equilibre':'python'):'texte';
  orientationCorpus.onchange();appliquerOrientation.click();
}
function choisirBut(id){
  if(id){
    if(!objectifs.has(id))objectifs.add(id);
    else if(objectifs.size>1)objectifs.delete(id);
  }
  const g=objectifsPlan();
  for(const b of $('objectifs').children){
    const actif=objectifs.has(b.dataset.but);
    b.setAttribute('aria-pressed',String(actif));
    b.setAttribute('aria-disabled',String(actif&&objectifs.size===1));
  }
  $('aide-objectifs').textContent=objectifs.size===1?'Plusieurs choix possibles. Garde au moins une compétence.':
    objectifs.size+' compétences sélectionnées. Clique à nouveau pour retirer un choix.';
  const conseils=Object.keys(buts).filter(k=>objectifs.has(k)).map(k=>{
    const v=buts[k];
    const contenu=[['Socle',v.socle],['Adaptation supervisée (SFT)',v.sft],['Évaluation',v.test]]
      .map(([t,d])=>'<p><b>'+t+'</b> '+d+'</p>').join('');
    return objectifs.size===1?contenu:'<details><summary>'+v.titre+'</summary>'+contenu+'</details>';
  }).join('');
  $('itineraire').innerHTML='<h3>Parcours conseillé</h3>'+conseils+
    '<div class="actions"><button id="partir-socle">Créer une base</button><button id="partir-sft">Adapter le modèle actif</button></div><small class="hint">Ces raccourcis préparent les réglages. Continuer conserve ta configuration actuelle.</small>';
  $('partir-socle').onclick=()=>{
    regler({mode:'nouveau',base:'',etage_actif:-1,lr_auto:true,extension:false});
    melangeConseille();allerEtape(1);
  };
  capacitesActives();
  $('partir-sft').onclick=()=>{
    if(!$('models').value){message(new Error('Sélectionne un modèle actif ou crée une base.'));return;}
    regler({mode:'finetune',base:$('models').value,extension:false,lr_auto:true,etage_actif:-1,data:'',hf_dataset:'',train_file:'',val_file:''});
    $('corpus-sft-profil').value=g.profil;$('corpus-sft-profil').onchange();
    allerEtape(1);
  };
  estimer();
}
$('objectifs').onclick=e=>{const b=e.target.closest('[data-but]');if(b)choisirBut(b.dataset.but);};
// La stratégie visible reste celle du formulaire, même si le moteur INT4
// identifie la reprise par son volume et son dossier.
const constructionUI={page:0,choix:'',validation:''};
function modeleSimple(){return document.body.classList.contains('mode-simple');}
function langageModele(fr,en){return document.documentElement.lang==='en'?en:fr;}
function strategiesModele(){
  const t=langageModele;
  return {
    nouveau:[t('Créer un modèle','Create a model'),t('Je pars de zéro. Tous les poids sont neufs.','I start from scratch with fresh weights.')],
    resume:[t('Continuer à apprendre','Continue training'),t('Je reprends une sauvegarde avec ses poids, ses pas et son optimiseur.','I resume from saved weights, step and optimizer state.')],
    coudre:[t('Coudre les étages','Align all stages'),t('Comme une répétition générale, tous les étages apprennent ensemble. La dernière prédiction guide la correction jusqu’à E0. La base reste intacte.','Like a dress rehearsal, all stages learn together. The final prediction sends feedback all the way to E0. Your original checkpoint stays intact.')],
    ajouter_etage:[t('Ajouter un étage','Add a stage'),t('Je garde ce qui existe et j’entraîne une nouvelle partie au-dessus.','I keep the existing stages and train a new one on top.')],
    finetune:[t('Adapter un modèle','Fine-tune a model'),t('Je garde les poids et je repars avec un nouvel optimiseur. Pour le dialogue, je fournirai des exemples de réponses.','I keep the weights and start with a fresh optimizer. For chat, I will provide example replies.')],
    greffe:[t('Réutiliser le premier étage','Reuse the first stage'),t('Je récupère E0 et son vocabulaire. Je reconstruis la suite avec des poids neufs.','I keep E0 and its vocabulary. Later stages start with fresh weights.')]
  };
}
function cleConstruction(c){
  return JSON.stringify([form.elements.mode.value,form.elements.base.value,c.volume_pages,c.reprise_pages,c.stockage,c.precision_experts,c.layers,c.width,c.etages,c.vocab,c.contexte,c.partage,profilsEtages(c),c.construction_int4,c.etage_actif,c.cycle_etages,c.cycle_sft_passages,c.device,c.gpu_aux,c.workers,c.tranche,c.cache_mio,c.mode_experts,c.retour_direct,c.anticiper,c.sauvegarde_minutes]);
}
function obstacleModele(c){
  const t=langageModele,mode=form.elements.mode.value,base=$('base'),option=base.selectedOptions[0];
  if(mode==='coudre'){
    const erreur=obstacleCouture(unifie.find(x=>x.id===base.value));
    if(erreur)return erreur;
  }
  if(mode!=='nouveau'&&(!base.value||!option||option.disabled))
    return t('Choisis une sauvegarde disponible dans la liste.','Choose an available checkpoint from the list.');
  if(c.reprise_pages||option?.dataset.int4&&mode!=='nouveau'){
    const m=pageActive(base.value);
    if(!m||m.nom!==c.reprise_pages||m.volume!==c.volume_pages||!['resume','ajouter_etage','coudre'].includes(mode))
      return t('La sauvegarde INT4 ne correspond plus au choix. Sélectionne à nouveau la base.','The INT4 checkpoint no longer matches. Select the base again.');
  }
  if(mode==='ajouter_etage'){
    const b=catalog.find(m=>m.id===base.value);
    if(c.stockage==='standard'?(!b||b.config.vision||b.checkpoint==='manifest.json'||c.etages!==b.config.etages+1):!c.construction_int4?.ajout)
      return t('Cette base ne permet pas cet ajout. Choisis une autre sauvegarde.','This base cannot be extended here. Pick another checkpoint.');
  }
  if(!$('construction-profils').hidden&&choixPreset.value&&choixPreset.value!==presetActif)
    return t('Clique sur Appliquer pour utiliser ce profil ou efface la sélection.','Apply this profile or clear the selection.');
  return '';
}
function questionsModele(c,mode,t,materiel=''){
  const ajout=mode==='ajouter_etage',neuf=mode==='nouveau',pages=c.stockage!=='standard';
  const questions=[];
  const ajouter=(id,titre,question='',conseil='')=>questions.push({id,titre,question,conseil});
  ajouter('strategie',t('Stratégie','Strategy'));
  ajouter('base',neuf?t('Départ','Start'):t('Base','Checkpoint'),
    neuf?t('Avec quels réglages commencer ?','Which settings should I start with?'):t('Quel modèle veux-tu utiliser ?','Which model do you want to use?'),
    neuf?t('Un profil remplit les réglages pour toi. Clique sur Appliquer pour le choisir. Tu pourras ensuite modifier chaque partie.','A preset fills in the settings for you. Click Apply to use it. You can adjust each part next.'):
    t('Vérifie le nom et le numéro du dernier pas. La taille seule ne suffit pas pour reconnaître ta sauvegarde.','Check the name and the last step number. Size alone cannot identify your checkpoint.'));
  ajouter('machine',t('Matériel','Hardware'),t('Qui fait le travail ?','Which device does the work?'),
    materiel+t(' Laisse les workers vides si tu travailles sur cette machine seule.',' Leave workers blank when using only this machine.'));
  ajouter('architecture',ajout?t('Nouvel étage','New stage'):t('Architecture','Architecture'),
    ajout?t('Que va apprendre E','What will E')+(c.etages-1)+t(' ?',' learn?'):t('Comment le modèle est-il construit ?','How is the model built?'),
    (ajout?t('Le nouvel étage relit le travail du précédent. Pour commencer, garde les dimensions proposées. ','The new stage builds on the previous one. Start with the suggested dimensions. '):
    !neuf&&mode!=='greffe'?t('La sauvegarde fixe les dimensions grisées. ','The checkpoint determines the locked dimensions. '):'')+
    t('Chaque couche retravaille le texte. Ajouter des couches demande plus de calcul. Avec des experts, le Top-K indique combien de spécialistes travaillent sur chaque token.','Each layer processes the text again. More layers require more computation. With experts, Top-K is how many specialists work on each token.'));
  ajouter('memoire',t('Mémoire','Memory'),t('Où garder les poids ?','Where should the weights live?'),
    c.reprise_pages?t('Garde le format de la sauvegarde. La RAM limite les lectures du disque. Le disque économise de la RAM au prix de transferts plus fréquents.','Keep the checkpoint format. RAM reduces disk reads. Disk saves RAM at the cost of more transfers.'):
    t('Commence en standard si le modèle tient sur ta carte. Pour un grand modèle à experts, INT4 garde les spécialistes compressés en RAM ou sur disque. Surveille les jauges avant de continuer.','Start with standard storage if the model fits on your GPU. For large expert models, INT4 keeps compressed specialists in RAM or on disk. Check the memory gauges before continuing.'));
  if(pages){
    ajouter('transferts',t('Transferts','Transfers'),t('Comment alimenter la carte graphique ?','How should the GPU receive experts?'),
      (c.reprise_pages?t('La sauvegarde fixe la tranche à ','The checkpoint fixes the group size at ')+c.tranche+t(' experts. ',' experts. '):t('Réduis la tranche si la mémoire vidéo manque. ','Reduce the group size to save video memory. '))+
      t('Un cache plus grand évite des allers-retours mais occupe davantage la carte. Le préchargement prépare la tranche suivante pendant le calcul. Ces réglages ne changent pas le Top-K.','A larger cache avoids transfers but uses GPU memory. Prefetching prepares the next group during computation. These settings do not change Top-K.'));
    ajouter('sauvegarde',t('Sauvegardes','Saving'),t('Quand enregistrer le travail ?','When should progress be saved?'),
      c.stockage==='ram'?t('Un intervalle court protège mieux contre une panne mais écrit plus souvent sur disque. La sauvegarde attend la fin du paquet en cours.','A short interval protects more work against crashes but writes to disk more often. Saving waits until the current group of batches finishes.'):
      t('Chaque paquet terminé est enregistré. Tu pourras régler sa taille dans Budget. Un grand paquet espace les écritures et retarde un arrêt propre.','Every completed group of batches is saved. Set its size under Budget. Larger groups mean fewer writes and a longer wait for a clean stop.'));
  }
  if(pages&&c.construction_int4?.actif>0)ajouter('joint',t('Consolidation','Consolidation'),t('Le voisin doit-il aussi apprendre ?','Should the previous stage learn too?'),
    t('Choisis Gel strict pour garder les anciens poids intacts. En automatique, les deux derniers étages concernés peuvent apprendre ensemble pendant les derniers 5 % des pas si la mémoire suffit. Manuel te laisse choisir le nombre de pas. La passe globale reste une opération séparée.','Choose strict freezing to preserve earlier weights. Automatic mode lets the active stage and its predecessor train together for the final 5% of steps if memory allows. Manual mode lets you set the step count. Global training is separate.'));
  ajouter('film',t('Simulation','Simulation'),t('Comment le texte va-t-il traverser le modèle ?','How will text move through the model?'),
    t('Observe le trajet pendant l’entraînement puis passe à Génération pour voir comment le modèle écrit. Cette animation illustre tes réglages. Elle ne lance aucun calcul d’entraînement.','Watch training, then switch to Generation to see how the model writes. This illustration uses your settings without starting training.'));
  ajouter('bilan',t('Résultat','Preview'),t('Est-ce bien ce que tu veux construire ?','Is this what you want to build?'),
    t('Vérifie la base et les étages qui apprendront. Clique sur une étape précédente pour la corriger. Valider ouvre le choix des données.','Check the base and the stages that will train. Select an earlier step to make changes. Confirm to choose the data.'));
  return questions;
}
function presenterQuestion(q,simple,c,avis){
  const id=q.id,bloc=$('modele-direct');
  bloc.dataset.question=simple?id:'';
  const intro=$('construction-question');
  $('aide-choix-modele').hidden=!simple;
  if(simple)htmlSiChange($('aide-choix-modele'),comparerDecision(1,id,c,avis));
  intro.hidden=!simple||!q.question;
  htmlSiChange(intro,'<h3>'+esc(q.question)+'</h3><p>'+esc(q.conseil)+'</p>');
  const voir=(el,...ids)=>el.classList.toggle('hors-question',simple&&!ids.includes(id));
  voir($('construction-machine'),'machine');
  voir($('construction-reglages'),'architecture','memoire','transferts','sauvegarde');
  $('stockage').querySelector('[value="standard"]').disabled=!!c.reprise_pages;
  form.elements.tranche.readOnly=!!c.reprise_pages;
  for(const el of $('reglages-pages').children){
    if(el.tagName==='DETAILS'||el.id==='schema-pages')voir(el,'transferts');
    else if(['cadence-ram','cadence-disque','chemin-pages','relire-pages'].includes(el.id)||el.contains($('volume-pages')))voir(el,'sauvegarde');
    else voir(el);
  }
  voir($('construction-pages'),'architecture','joint');
  voir($('construction-apercu'),'bilan');
  for(const el of $('construction-reglages').children){
    if(el.tagName==='SUMMARY')continue;
    if(el.contains($('stockage'))||el.id==='choix-precision')voir(el,'memoire');
    else if(el.id==='avance-modele')voir(el,'transferts','sauvegarde');
    else if(el.id==='dimensions'||el.classList.contains('profil-etages'))voir(el,c.construction_int4?.ajout?'':'architecture');
    else voir(el);
  }
  for(const el of $('construction-pages').children){
    if(el.tagName==='SUMMARY')continue;
    if(['coordination-int4','impact-int4','batch-paire'].includes(el.id))voir(el,'joint');
    else if(el.id==='schema-construction')voir(el,'architecture','joint');
    else if(el.id==='nouvel-int4'||el.id==='creer-e0'||el.id==='parcours-3060'&&!c.construction_int4?.ajout)voir(el,'architecture');
    else voir(el);
  }
  for(const el of [$('greffe-info'),$('ajout-etage-info'),$('recette-reprise-info')])voir(el,'architecture');
  for(const el of bloc.querySelectorAll('details')){
    if(simple&&!el.closest('.hors-question,#mouvement')&&!el.open)el.open=true;
  }
  const film=$('mouvement');
  if(simple){
    film.querySelector('.mv-data').open=true;
    if(film.parentElement!==$('construction-film'))$('construction-film').append(film);
    film.hidden=id!=='film';
    film.open=!film.hidden;
  }else restaurerFilm();
}
function restaurerFilm(){
  const film=$('mouvement');
  if(film.parentElement===$('construction-film')){
    film.hidden=false;film.open=false;film.querySelector('.mv-data').open=false;
    $('place-film').after(film);
  }
}
function afficherConstructionUI(c,params,avis){
  const simple=modeleSimple(),mode=form.elements.mode.value,t=langageModele;
  const ui=constructionUI,strategies=strategiesModele(),neuf=mode==='nouveau';
  if(ui.choix!==mode){ui.choix=mode;ui.page=0;ui.validation='';}
  if(ui.validation&&ui.validation!==cleConstruction(c))ui.validation='';
  for(const opt of choixPreset.options){
    const incompatible=simple&&opt.value&&(presets[opt.value]?.mode||'nouveau')!==mode;
    if(incompatible&&opt.selected){choixPreset.value='';actualiserFichePreset();}
    if(opt.hidden!==!!incompatible)opt.hidden=!!incompatible;
  }
  for(const group of choixPreset.querySelectorAll('optgroup')){
    const vide=Array.from(group.children).every(opt=>opt.hidden);
    if(group.hidden!==vide)group.hidden=vide;
  }
  const manque=obstacleModele(c);
  if(ui.page>=2&&manque)ui.page=1;
  const questions=questionsModele(c,mode,t,descriptionMachine(c.device,avis.cartes,avis.aux?{nom:avis.aux}:null,t));
  ui.page=Math.min(ui.page,questions.length-1);
  const p=ui.page;
  const cleVue=mode+':'+simple;
  if(ui.vue!==cleVue){
    ui.vue=cleVue;
    $('construction-profils').open=!simple||neuf;
    for(const id of ['construction-machine','construction-reglages','construction-pages'])$(id).open=!simple;
  }
  $('ajout-plan').classList.toggle('resume-deja-visible',simple);
  $('construction-nav').hidden=$('construction-cartes').hidden=$('construction-depart').hidden=$('construction-apercu').hidden=!simple;
  $('strategie-native').hidden=simple;
  $('construction-choix').hidden=simple&&p!==0;
  $('construction-source').hidden=simple&&p!==1;
  $('construction-base').hidden=simple&&neuf;
  $('construction-profils').hidden=simple&&(['greffe','ajouter_etage','coudre'].includes(mode)||!neuf&&!Array.from(choixPreset.options).some(opt=>opt.value&&!opt.hidden)&&!$('preset-recherche').value&&!Object.values(presets).some(p=>p.mode===mode));
  $('construction-resultat').hidden=simple&&p<2;
  presenterQuestion(questions[p],simple,c,avis);
  if(!simple)return;
  const noms=questions.map(q=>q.titre);
  htmlSiChange($('construction-nav'),noms.map((x,i)=>'<button type="button" class="subtle" data-construction="'+i+'" '+(i>p?'disabled':'')+' aria-current="'+(i===p?'step':'false')+'">'+(i+1)+' · '+x+'</button>').join(''));
  htmlSiChange($('construction-cartes'),'<h3>'+t('Que veux-tu faire ?','What do you want to do?')+'</h3>'+Object.entries(strategies).map(([k,[titre,texte]])=>'<button type="button" class="subtle" data-strategie="'+k+'" aria-pressed="'+(k===mode)+'"><strong>'+titre+'</strong><span>'+texte+'</span></button>').join(''));
  const nom=neuf?(presetActif&&choixPreset.value===presetActif?choixPreset.selectedOptions[0].textContent:t('Poids neufs','Fresh weights')):$('base').selectedOptions[0]?.textContent||'';
  const description=n(c.etages)+(c.etages===1?t(' étage · ',' stage · '):t(' étages · ',' stages · '))+n(c.layers)+t(' couches · ',' layers · ')+tailleModele({params})+t(' de paramètres',' parameters');
  const ajout=mode==='ajouter_etage',ancien=c.etages-1;
  const action=ajout?t('Ajout de E','Adding E')+ancien+' · '+ancien+' → '+c.etages+t(' étages',' stages'):
    strategies[mode][0];
  texteSiChange($('construction-depart'),manque||action+' · '+nom+' · '+description+(neuf?t(' · Choisis un profil et clique sur Appliquer ou garde ces réglages.',' · Apply a profile or keep these settings.'):''));
  const blocs=profilsEtages(c).map((e,i)=>{
    const nouveau=neuf||ajout&&i===ancien||mode==='greffe'&&i>0;
    return '<span class="'+(nouveau?'stage-neuf':'')+'"><b>E'+i+'</b> · '+n(e.couches)+(e.couches===1?t(' couche',' layer'):t(' couches',' layers'))+'<br>'+ (nouveau?t('Poids neufs','Fresh weights'):t('Poids repris','Loaded weights'))+'</span>';
  });
  const detail=ajout?(c.construction_int4?$('ajout-phase').textContent:t('Les anciens étages sont gelés. Seul le nouvel étage apprend.','Earlier stages are frozen. Only the new stage trains.')):strategies[mode][1];
  const execution=ajout?'':c.etages===1?t('E0 apprend seul.','E0 trains on its own.'):c.etage_actif>=0?t('Seul E','Only E')+c.etage_actif+t(' apprend.',' trains.'):
    c.cycle_etages||c.cycle_sft_passages?t('Les étages apprennent à tour de rôle.','Stages train in turn.'):
    c.profondeur===0?t('La correction part de la sortie finale et remonte les étages.','The final prediction guides corrections across stages.'):
    c.profondeur===1?t('Chaque étage apprend à partir de sa propre prédiction.','Each stage learns from its own prediction.'):
    t('Les étages apprennent par groupes.','Stages learn in groups.');
  const materiel=$('devices').selectedOptions[0]?.textContent||c.device;
  const recap=[materiel,$('stockage').selectedOptions[0]?.textContent];
  if(c.stockage!=='standard'){
    recap.push(c.tranche+t(' experts par tranche',' experts per group'),(c.cache_adaptatif?t('Cache GPU au plus ','GPU cache up to '):t('Cache GPU ','GPU cache '))+c.cache_mio+t(' Mio',' MiB'),
      c.stockage==='ram'?t('Sauvegarde toutes les ','Save every ')+c.sauvegarde_minutes+' min'+t(' en fin de paquet',' at the next group boundary'):t('Sauvegarde à chaque paquet','Save after each group'));
  }
  htmlSiChange($('construction-apercu'),'<strong>'+action+'</strong><p>'+esc(nom)+'</p><div class="construction-blocs">'+blocs.join('')+'</div><p>'+description+'</p>'+esc(detail)+' '+execution+(ajout?' '+t('La passe globale se prépare séparément après la sauvegarde.','Set up global training separately after saving.'):'')+'<p class="hint">'+recap.filter(Boolean).map(esc).join(' · ')+'</p>');
  if(pagePlan===1){
    $('suivant').disabled=p===1&&!!manque;
    $('suivant').textContent=p===0?strategies[mode][0]+' →':p===questions.length-1?t('Valider ce modèle · Données →','Confirm model · Data →'):t('Suite · ','Next · ')+noms[p+1]+' →';
    document.querySelector('#train .simulator').hidden=p<2||questions[p].id==='film';
    document.querySelector('#train .explain').hidden=true;
  }
}
function pageConstruction(i){
  constructionUI.page=i;
  estimer();
  $('titre-etape').focus({preventScroll:true});
  $('parcours').scrollIntoView({block:'start'});
}
$('construction-nav').onclick=e=>{
  const b=e.target.closest('[data-construction]');
  if(b&&!b.disabled)pageConstruction(+b.dataset.construction);
};
$('construction-cartes').onclick=e=>{
  const b=e.target.closest('[data-strategie]');
  if(!b)return;
  const mode=b.dataset.strategie;
  if(form.elements.mode.value!==mode){
    form.elements.mode.value=mode;
    form.elements.mode.onchange();
    choixPreset.value='';presetActif=null;actualiserFichePreset();$('preset-etat').hidden=true;
  }
  constructionUI.choix=mode;
  constructionUI.validation='';
  pageConstruction(1);
};
new MutationObserver(()=>{
  if([1,2,3].includes(pagePlan))allerEtape(pagePlan,false);
  else estimer();
}).observe(document.body,{attributes:true,attributeFilter:['class']});
new MutationObserver(()=>{if(telemetrie?.ressources)cartesAux(telemetrie.ressources.gpu);estimer();}).observe(document.documentElement,{attributes:true,attributeFilter:['lang']});
// Les mêmes contrôles et les mêmes valeurs servent aux deux modes du Studio.
const parcoursAtelier = {
  2:{id:'',options:new Set()},3:{id:'',options:new Set()}
};
function questionsAtelier(page,c,t){
  const liste=[], f=form.elements,champ=k=>f[k].closest('label');
  const ajouter=(id,titre,question,aide,...zones)=>liste.push({id,titre,question,aide,zones:zones.filter(Boolean)});
  const choix=parcoursAtelier[page].options;
  const sft=estSft(c)&&!c.geler_llm;
  if(page===2){
    const hf=$('source').value==='hf',libre=$('donnees-libres');
    const source=$('source').closest('.fields');
    if(dossierChoisi){
      ajouter('confirme',t('Corpus choisi','Selected corpus'),t('Est-ce le bon dossier ?','Is this the right folder?'),
        t('Ce dossier est la seule source. Les textes de validation restent à part pour mesurer les progrès. Utilise « Changer de source » pour le remplacer.','This folder is the only source. Validation texts are kept separate to measure progress. Use Change source to replace it.'),$('corpus-confirme'));
      return liste;
    }
    if(recitsActifs){
      ajouter('recits',t('Récits','Stories'),t('Quelle part de scènes construites ?','How many designed scenes?'),
        t('Ces scènes changent un détail pour vérifier si le modèle suit le fil. Garde des récits naturels pour varier le style.','These scenes change one detail to test whether the model follows the story. Keep natural stories for variety.'),$('recits-plan'));
    }else{
      ajouter('source',t('Source','Source'),sft?t('Quels dialogues veux-tu apprendre ?','Which conversations should the model learn?'):t('D’où viennent les textes ?','Where will the texts come from?'),
        sft?t('Utilise un corpus prêt ou choisis tes propres fichiers. Si tu n’en as pas encore, sélectionne la préparation de dialogues ci-dessous.','Use a ready-made corpus or choose your own files. If you have none yet, select the dialogue builder below.'):
        t('Hugging Face lit des textes en ligne. En local, choisis un fichier ou un dossier contenant train.txt et validation.txt. Un fichier de validation séparé permet de tester le modèle sur d’autres textes.','Hugging Face reads online texts. For local data, choose a file or a folder with train.txt and validation.txt. A separate validation file lets you test on different texts.'),
        sft&&$('sft-disponibles'),source, !sft&&hf&&$('suggerer-source'));
      const depart=liste.at(-1);
      depart.options=c.vision?[]:sft?[['dialogues',t('Préparer de nouveaux dialogues','Build new conversations')]]:
        hf?[['depot',t('Choisir un dépôt parmi les suggestions','Choose a suggested repository')],['recette',t('Composer un mélange','Build a blend')]]:[];
      if(sft&&choix.has('dialogues')&&!$('preparation-supervisee').hidden)
        ajouter('dialogues',t('Dialogues','Dialogues'),t('Quelles réponses montrer au modèle ?','What answers should the model see?'),
          t('Choisis une recette puis prépare le corpus. Une recette décrit les exemples à fabriquer. Vérifie le dossier obtenu avant de continuer.','Choose a recipe and prepare the corpus. A recipe describes the examples to create. Check the resulting folder before continuing.'),$('preparation-supervisee'));
      if(!sft&&hf&&choix.has('depot'))
        ajouter('depot',t('Dépôt','Repository'),t('Quel dépôt lire ?','Which repository should be read?'),t('Appliquer remplace la source active. Le streaming lit les textes au fur et à mesure.','Applying replaces the active source. Streaming reads texts as needed.'),$('sft-hf-brut'));
      if(!sft&&hf&&choix.has('recette'))
        ajouter('recette',t('Mélange','Blend'),t('Quel type de texte privilégier ?','Which texts should be most common?'),t('Choisis une orientation puis applique les proportions. Vérifie ensuite la source retenue.','Choose a focus and apply its proportions. Check the resulting source before continuing.'),$('melange-brut'));
      if(!sft&&!$('sft-pretrain').hidden){
        const controle=id=>$('corpus-'+id).closest('label');
        ajouter('lecture',t('Lecture','Reading'),t('Veux-tu régler la lecture des textes ?','Do you want to customize how texts are read?'),
          t('Cette case détermine comment Synchro prépare les textes avant de les donner au modèle. Elle ne modifie pas les fichiers d’origine.','This controls how Synchro prepares texts before the model reads them. It leaves the original files unchanged.'),controle('on'));
        const o=c.atelier_corpus;
        if(o){
          ajouter('fenetres',t('Fenêtres','Windows'),t('Mettre plusieurs textes dans une même fenêtre ?','Pack several texts into one window?'),
            t('Un marqueur sépare les textes, mais le modèle peut encore voir le précédent. Coche puis décoche pour comparer la barre.','A marker separates documents, but the model can still see the previous text. Toggle packing to compare the bars.'),controle('pack'),$('corpus-schema'));
          ajouter('unite',t('Proportions','Proportions'),t('Que signifie une part de 20 % ?','What does a 20% share mean?'),
            o.unite==='documents'?t('Sur 100 documents, vise 20 textes de cette source. Si ces textes sont longs, ils peuvent représenter bien plus de 20 % de ce que le modèle lit.','Aim for 20 of every 100 documents from this source. Long documents may account for much more than 20% of what the model reads.'):
              t('Sur 100 tokens, vise en moyenne 20 tokens de cette source. Garde ce choix pour équilibrer le volume lu, même si les textes ont des longueurs différentes.','Aim for about 20 of every 100 tokens from this source. Keep this setting to balance reading volume even when texts vary in length.'),controle('unit'));
          ajouter('langue',t('Langue','Language'),t('Quelles langues conserver ?','Which languages should be kept?'),
            t('Pour un corpus multilingue, garde toutes les langues. La détection repose sur des indices simples. Filtrer peut éliminer du code ou des phrases courtes. Cela ne traduit pas les textes.','Keep all languages for a multilingual corpus. Detection uses simple clues and may discard code or short sentences. It does not translate text.'),controle('lang'));
          ajouter('relecture',t('Relecture','Repeating sources'),t('Que faire quand une source est épuisée ?','What happens when a source runs out?'),
            o.recycler?t('Le petit recueil recommence pendant que le grand continue. Les proportions restent plus stables, mais le modèle peut mémoriser les textes répétés.','The smaller collection restarts while the larger one continues. This keeps shares steadier, but the model may memorize repeated texts.'):
              t('Le petit recueil attend que les autres soient terminés. Il sera moins souvent répété, mais sa part peut diminuer.','The smaller collection waits for the others to finish. Its texts repeat less often, but its share may shrink.'),controle('recycle'),$('corpus-legacy-server'));
          ajouter('doublons',t('Doublons','Duplicates'),t('Écarter les copies exactes ?','Remove exact copies?'),
            t('Le lecteur compare chaque texte aux 2 048 derniers textes acceptés, sans tenir compte des espaces ni des majuscules. Cette vérification ne couvre pas tout le corpus.','Each text is compared with the last 2,048 accepted texts, ignoring spaces and capitalization. This check does not cover the entire corpus.'),controle('dedup'));
          ajouter('variantes',t('Variantes','Near duplicates'),t('Écarter aussi les textes presque identiques ?','Also skip nearly identical texts?'),
            t('Deux articles peuvent différer par quelques mots. Ce contrôle supplémentaire compare des groupes de mots dans les textes de 40 mots ou plus. Il demande du temps CPU et peut écarter des variantes utiles.','Two articles may differ by only a few words. This extra check compares word groups in texts of at least 40 words. It uses CPU time and may discard useful variants.'),controle('proches'));
          ajouter('score',t('Tri','Scoring'),t('Sur quels indices trier les textes ?','What should texts be scored on?'),
            t('Choisis le mode adapté au domaine pour mêler langues, code et maths. Les modes français privilégient les récits ou les explications. Aucun score ne vérifie la vérité du contenu. Sans tri, tous les textes passent cette étape.','Choose domain-aware scoring for a mix of languages, code and math. French modes favor stories or explanations. Scores do not verify factual accuracy. With scoring off, all texts pass this step.'),controle('pedagogie'));
          if(o.pedagogie&&o.pedagogie!=='non')ajouter('seuil',t('Seuil','Threshold'),t('Quelle note minimale exiger ?','What minimum score should be required?'),
            t('Un seuil de 40 sur 100 écarte les textes notés en dessous de 40. Il ne garantit pas de conserver 40 % des textes. Un seuil élevé peut éliminer de bonnes réponses courtes.','A threshold of 40 out of 100 rejects texts scoring below 40. It does not keep a fixed 40% of texts. High thresholds may discard useful short answers.'),controle('seuil'));
          ajouter('filtre',t('Bruit','Noise'),t('Écarter les textes courts ou répétitifs ?','Skip short or repetitive texts?'),
            t('Ce filtre peut nettoyer des pages web. Laisse-le désactivé si tu veux conserver des formules, des dialogues brefs ou du code.','This filter can clean up web pages. Leave it off to keep formulas, short dialogues or code.'),controle('quality'));
          if(hf){
            const melange=$('corpus-stage').closest('details');
            ajouter('composition',t('Mélanges','Blends'),t('Faut-il personnaliser le mélange ?','Customize the blend?'),
              t('Continue sans rien sélectionner pour garder la recette actuelle. Tu peux aussi modifier les proportions par compétence ou choisir une recette pour un étage.','Continue without selecting anything to keep the current recipe. You can also adjust skill proportions or set a recipe for a stage.'));
            liste.at(-1).options=[['etages',t('Ajuster les sources par étage','Adjust sources per stage')],['domaines',t('Répartir par compétence','Set skill proportions')]];
            if(choix.has('etages'))ajouter('etages',t('Étages','Stages'),t('Qui lit quoi ?','Which stage reads which texts?'),
              t('Le mélange commun est utilisé par défaut. Choisis un étage seulement pour lui donner une recette différente, puis applique les poids.','The shared blend is used by default. Choose a stage only to give it a different recipe, then apply the weights.'),
              ...[...melange.children].filter(el=>!el.contains($('domaines-liste'))));
            if(choix.has('domaines'))ajouter('domaines',t('Compétences','Skills'),t('Combien de place pour chaque compétence ?','How much space for each skill?'),
              t('Les poids sont relatifs. Un poids de 2 vise deux fois la part d’un poids de 1. Appliquer remplace le mélange commun.','Weights are relative. A weight of 2 targets twice the share of a weight of 1. Applying replaces the shared blend.'),$('domaines-liste').closest('details'));
          }
        }
      }
      if(hf)ajouter('extraits',t('Extraits','Samples'),t('Ces textes correspondent-ils au projet ?','Do these texts fit the project?'),
        t('Demande un aperçu pour contrôler la langue et le contenu avant de lancer. Quelques extraits ne représentent pas tout le corpus.','Request a preview to check the language and content before training. A few samples cannot represent the whole corpus.'),libre.querySelector('[data-source="hf"].aide-pas'));
    }
    ajouter('verification',t('Vérification','Review'),t('Sur quoi le modèle va-t-il apprendre ?','What will the model learn from?'),
      t('Garde la graine proposée pour comparer deux essais. Pour reproduire les mêmes textes, conserve aussi leur version et leur ordre.','Keep the proposed seed to compare runs. To repeat the same texts, keep the same data version and order too.'),champ('seed'));
    return liste;
  }
  ajouter('lot',t('Batch','Batch'),t('Combien de fenêtres à la fois ?','How many windows at a time?'),
    t('Un batch est le groupe de fenêtres traité à chaque pas. Un grand batch peut accélérer le calcul mais occupe plus de mémoire. En cas de manque de VRAM, commence par le réduire.','A batch is the group of windows processed at each step. Larger batches can improve throughput but use more memory. Reduce this first if VRAM is tight.'),champ('batch'),$('faisabilite-pages'));
  const auto=sft&&!$('sft-auto-zone').hidden&&$('sft-auto').checked;
  ajouter('pas',t('Durée','Length'),t('Combien de pas prévoir ?','How many steps?'),
    sft?t('Commence par un passage sur les dialogues. Le mode automatique adapte les pas au corpus et au batch. Décoche Budget automatique pour saisir les pas et la fréquence de validation.','Start with one pass over the dialogues. Automatic mode adjusts steps to the corpus and batch. Uncheck automatic budgeting to set steps and validation frequency yourself.'):
    t('Un pas correspond à une mise à jour. Doubler les pas double le volume prévu à batch constant. Les tokens estimés dépendent du remplissage réel des fenêtres.','One step is one update. Doubling steps doubles the planned volume at the same batch size. Estimated tokens depend on actual window fill.'),
    $('sft-auto-zone'),$('aide-pas-sft'),$('passage-recommande'),champ('pas'),$('budget-flux'),$('budget-guide'));
  ajouter('lr',t('Apprentissage','Learning'),t('Quelle taille de correction ?','How large should each correction be?'),
    t('Garde le taux automatique pour commencer. Trop haut, il peut dégrader ce qui a été appris. Trop bas, les progrès seront lents.','Start with the automatic learning rate. Too high can damage previous learning. Too low slows progress.'),champ('lr'),$('lr-auto').closest('.checks'),...(c.stockage!=='standard'?[$('lr-pages')]:[]));
  ajouter('validation',t('Contrôle','Checks'),t('Quand mesurer les progrès ?','When should progress be checked?'),
    (auto?t('Le budget automatique règle la fréquence. Pour la modifier, reviens à Durée. ','Automatic budgeting sets the frequency. Return to Length to change it. '):'')+
    t('La validation utilise des exemples à part. La faire souvent détecte les problèmes plus tôt mais ralentit le travail. Un paquet regroupe plusieurs pas et peut retarder un arrêt propre.','Validation uses held-out examples. Frequent checks catch problems earlier but take time. A group of steps can delay a clean stop.'),champ('report'),champ('refresh'));
  ajouter('correction',t('Correction','Correction'),t('Quels étages doivent apprendre ensemble ?','Which stages should learn together?'),
    c.construction_int4?t('La construction paginée fixe les étages entraînés. La passe globale se prépare ensuite depuis la nouvelle sauvegarde.','Paged growth determines which stages train. Set up a global pass later from the new checkpoint.'):
    t('Garde Automatique en cas de doute. En global, l’erreur finale remonte le modèle. En local, chaque étage corrige sa propre prédiction.','Keep Automatic if unsure. Global mode sends the final error back through the model. In local mode each stage corrects its own prediction.'),
    $('profondeur').closest('fieldset'),!$('reglage-consolidation').hidden&&$('reglage-consolidation'));
  const options=[
    ['memoire',t('Économiser la mémoire','Save memory'),t('Le recalcul des activations économise de la mémoire en échange de calcul supplémentaire. Le transfert en RAM peut ralentir chaque pas.','Recomputing activations saves memory at the cost of more computation. Offloading to RAM can slow each step.'),$('options')],
    ['ciblage',t('Cibler les étages','Target stages'),t('Geler certains étages réduit le travail mais les empêche de s’adapter. Un professeur ou des répliques demandent des ressources supplémentaires.','Freezing stages saves work but prevents adaptation. Teachers and replicas require additional resources.'),$('eff-options')],
    ['contexte',t('Réinjecter le contexte','Reinject context'),t('Chaque étage reçoit aussi la représentation de départ. Conserve le réglage de la base lors d’une reprise.','Each stage also receives the initial representation. Keep the saved setting when resuming.'),$('reinjection')],
    ['sortie',t('Sortie anticipée','Early exit'),t('Le contrôleur estime si un étage peut répondre plus tôt. Compare la qualité et le débit avant de l’utiliser.','The controller estimates whether an earlier stage can answer. Compare quality and speed before using it.'),f.controleur_auto.closest('.guide')],
    ['jury',t('Comparer les prédictions','Compare predictions'),t('Un arbitre apprend à combiner les avis des étages. Compare le résultat avec la sortie finale seule.','An arbiter learns to combine stage predictions. Compare it with the final stage alone.'),$('conseil-etages')],
    ['vitesse',t('Choisir le moteur','Choose the engine'),t('Teste un seul changement à la fois et compare le débit sur le même lot.','Try one change at a time and compare throughput on the same batch.'),f.moteur.closest('details')],
    ['gpu',t('Accélérer le GPU','Speed up GPU computation'),t('Les kernels spécialisés dépendent du matériel. Mesure leur effet avant de les généraliser.','Specialized kernels depend on hardware. Measure their effect before wider use.'),$('kernel-mode').closest('details')]
  ].filter(x=>(x[0]!=='gpu'||c.device!=='cpu')&&x[3]&&!x[3].hidden&&!x[3].parentElement.closest('[hidden]:not([data-etape])'));
  liste.at(-1).options=options.map(([id,titre])=>[id,titre]);
  for(const [id,titre,texte,zone] of options)if(choix.has(id))ajouter(id,titre,titre,texte,zone);
  ajouter('cout',t('Bilan','Review'),t('Le budget te convient-il ?','Does the budget fit?'),
    t('Le coût horaire sert uniquement à estimer une dépense. Laisse zéro sur ta machine. Vérifie le volume et la mémoire avant le bilan final.','Hourly cost only estimates spending. Leave it at zero on your own machine. Check volume and memory before the final review.'),champ('cout_h'),$('budget-guide'),$('performance-guide'));
  return liste;
}
function erreurAtelier(page,q,c,t){
  if(page===2){
    if(q.id==='source'&&q.options?.some(([id])=>parcoursAtelier[2].options.has(id)))return '';
    if(dossierChoisi){
      try{verifierDossier(c);}catch{return t('Ce corpus ne convient pas à cette stratégie. Clique sur Changer de source.','This corpus is incompatible with the strategy. Choose Change source.');}
    }
    if(q.id==='depot'&&parcoursAtelier[2].options.has('recette'))return '';
    if(!recitsActifs&&!(c.hf_dataset||c.train_file||c.data||'').trim())
      return t('Indique une source ou reviens au choix des données pour en préparer une.','Enter a source or go back to prepare one.');
  }
  if(page===3&&q.id==='pas'&&!$('sft-auto-zone').hidden&&$('sft-auto').checked&&demandePasSft(c)){
    const bilan=mesurePasSft.cle===JSON.stringify(demandePasSft(c))?mesurePasSft.bilan:null;
    if(!calculPasSft(c,bilan).pas)return t('Analyse le corpus ou décoche Budget automatique pour saisir les pas.','Analyze the corpus or turn off automatic budgeting to enter steps.');
  }
  return '';
}
function afficherAtelier(page,c,avis){
  const root=document.querySelector('#formation [data-etape="'+page+'"]'),ui=parcoursAtelier[page];
  const intro=$('questions-'+page),t=langageModele;
  let comparaison=$('aide-choix-'+page);
  if(!comparaison){
    comparaison=document.createElement('div');
    comparaison.id='aide-choix-'+page;
    comparaison.translate=false;
    root.append(comparaison);
  }
  comparaison.hidden=!modeleSimple();
  intro.hidden=!modeleSimple();
  if(!modeleSimple()){
    root.querySelectorAll('.question-masquee').forEach(el=>el.classList.remove('question-masquee'));
    root.querySelectorAll('[data-ouvert-guide]').forEach(el=>{el.open=false;delete el.dataset.ouvertGuide;});
    return;
  }
  const questions=questionsAtelier(page,c,t);
  const index=Math.max(0,questions.findIndex(q=>q.id===ui.id)),q=questions[index];
  ui.id=q.id;
  // Conserver les nœuds du formulaire, leur état et leurs écouteurs.
  const chemin=new Set([intro,comparaison]);
  for(const zone of q.zones)for(let el=zone;el&&el!==root;el=el.parentElement)chemin.add(el);
  function parcourir(parent){
    for(const el of parent.children){
      const visible=chemin.has(el);
      el.classList.toggle('question-masquee',!visible);
      if(visible&&el!==intro&&el!==comparaison&&!q.zones.includes(el))parcourir(el);
    }
  }
  parcourir(root);
  for(const d of root.querySelectorAll('details')){
    if(!d.open&&!d.closest('.question-masquee,[hidden]')){d.dataset.ouvertGuide='';d.open=true;}
  }
  htmlSiChange(comparaison,comparerDecision(page,q.id,c,avis));
  const compact=questions.length>7;
  const debut=compact?Math.max(0,Math.min(index-1,questions.length-3)):0;
  const boutons=questions.map((v,i)=>compact&&(i<debut||i>=debut+3)?'':'<button type="button" class="subtle" data-question="'+v.id+'" aria-current="'+(i===index?'step':'false')+'" '+(i>index?'disabled':'')+'>'+(i+1)+' · '+esc(v.titre)+'</button>').join('');
  const options=(q.options||[]).map(([id,titre])=>'<button type="button" class="subtle" data-option="'+id+'" aria-pressed="'+ui.options.has(id)+'">'+(ui.options.has(id)?'✓ ':'+ ')+esc(titre)+'</button>').join('');
  const erreur=erreurAtelier(page,q,c,t);
  let bilan='';
  if(q.id==='verification')bilan=recitsActifs?t('Récits locaux','Local stories'):c.hf_dataset||
    (c.train_file?[c.train_file,c.val_file].filter(Boolean).join(' · '):c.data);
  if(q.id==='lot')bilan=n(c.batch)+' × '+n(c.contexte)+' = '+n(c.batch*c.contexte)+t(' positions au maximum par pas',' positions per step at most');
  if(q.id==='cout')bilan=n(c.pas)+t(' pas · batch ',' steps · batch ')+n(c.batch)+t(' · validation tous les ',' · validation every ')+n(c.report)+t(' pas',' steps');
  const progression=compact?'<div class="progression-questions"><span>'+t('Étape ','Step ')+(index+1)+' / '+questions.length+'</span><progress max="'+questions.length+'" value="'+(index+1)+'"></progress></div>':'';
  htmlSiChange(intro,progression+'<nav>'+boutons+'</nav><h3>'+esc(q.question)+'</h3><p>'+esc(q.aide)+'</p>'+
    (options?'<p class="hint">'+t('Facultatif · sélectionne les étapes à ajouter au parcours.','Optional · select steps to add to your workflow.')+'</p><div class="actions">'+options+'</div>':'')+
    (bilan?'<p class="aide-pas">'+esc(bilan)+'</p>':'')+(erreur?'<p class="alerte-question" role="status">'+esc(erreur)+'</p>':''));
  $('suivant').disabled=!!erreur;
  $('suivant').textContent=(questions[index+1]?t('Suite · ','Next · ')+questions[index+1].titre:page===2?t('Valider · Budget','Confirm · Budget'):t('Vérifier avant de lancer','Review before starting'))+' →';
}
function changerQuestion(page,id){
  parcoursAtelier[page].id=id;
  estimer();
  $('titre-etape').focus({preventScroll:true});
  $('parcours').scrollIntoView({block:'start'});
}
for(const page of [2,3]){
  $('questions-'+page).onclick=e=>{
    const b=e.target.closest('button');
    if(!b||b.disabled)return;
    const choix=parcoursAtelier[page].options,k=b.dataset.option;
    if(k){
      if(choix.has(k))choix.delete(k);else choix.add(k);
      estimer();
    }else changerQuestion(page,b.dataset.question);
  };
}
function deplacerAtelier(sens){
  if(!modeleSimple()||![2,3].includes(pagePlan))return false;
  const c=config(),liste=questionsAtelier(pagePlan,c,langageModele);
  const i=liste.findIndex(q=>q.id===parcoursAtelier[pagePlan].id);
  if(i<0)return false;
  if(sens>0){
    if(erreurAtelier(pagePlan,liste[i],c,langageModele))return true;
    const invalide=[...form.elements].find(e=>e.closest('[data-etape="'+pagePlan+'"]')&&e.getClientRects().length&&e.willValidate&&!e.validity.valid);
    if(invalide){invalide.reportValidity();return true;}
  }
  if(!liste[i+sens])return false;
  changerQuestion(pagePlan,liste[i+sens].id);return true;
}
function allerEtape(i,focus=true){
  if(modeleSimple()&&[2,3].includes(i)&&pagePlan<i)parcoursAtelier[i].id='';
  pagePlan=i;
  if(i!==1)restaurerFilm();
  $('ajout-plan').classList.toggle('resume-deja-visible',i===1&&modeleSimple());
  $('suivant').disabled=false;
  const rang=ordrePlan.indexOf(i);
  document.querySelectorAll('#train [data-etape]').forEach(el=>el.hidden=+el.dataset.etape!==i);
  for(const b of $('parcours').children)b.setAttribute('aria-current',+b.dataset.page===i?'step':'false');
  $('titre-etape').textContent=i===2&&dossierChoisi?'Données sélectionnées':titresPlan[i];$('numero-etape').textContent=(rang+1)+' / '+ordrePlan.length;
  $('precedent').hidden=i===0;$('suivant').hidden=i===4;$('lancer').hidden=i!==4;
  $('suivant').textContent=i===0?'Continuer →':'Suivant · '+(etapesPlan[ordrePlan[rang+1]]||'')+' →';
  document.querySelector('#train .simulator').hidden=![1,3,4].includes(i);
  document.querySelector('#train .explain').hidden=![1,3].includes(i);
  if([3,4].includes(i)&&!$('aide-pas-sft').hidden){
    $('aide-pas-sft').open=true;
    const demande=demandePasSft(config());
    if(demande&&mesurePasSft.cle!==JSON.stringify(demande))$('pas-sft-analyser').click();
  }
  estimer();
  if(focus){$('titre-etape').focus({preventScroll:true});$('parcours').scrollIntoView({block:'start'});}
  if(i===4){
    const version=++versionPlan;
    mesuresPlan=null;
    api('audits').then(r=>{if(version===versionPlan){mesuresPlan=r.modeles;estimer();}}).catch(()=>{mesuresPlan=[];estimer();});
  }
}
function naviguerFormation(i){
  if(modeleSimple()&&i>1){
    const c=config();
    if(constructionUI.validation!==cleConstruction(c)||obstacleModele(c)){
      allerEtape(1);
      message(new Error(langageModele('Valide le résultat prévu avec le bouton en bas de l’étape Modèle.','Confirm the preview using the button at the bottom of the Model step.')));
      return;
    }
    if(i>2&&erreurAtelier(2,{id:'verification'},c,langageModele)){
      parcoursAtelier[2].id='';
      allerEtape(2);return;
    }
  }
  allerEtape(i);
}
$('parcours').onclick=e=>{const b=e.target.closest('[data-page]');if(b)naviguerFormation(+b.dataset.page);};
$('precedent').onclick=()=>{
  if(deplacerAtelier(-1))return;
  if(modeleSimple()&&pagePlan===1&&constructionUI.page>0)return pageConstruction(constructionUI.page-1);
  allerEtape(ordrePlan[ordrePlan.indexOf(pagePlan)-1]);
};
$('suivant').onclick=()=>{
  if(deplacerAtelier(1))return;
  if(modeleSimple()&&pagePlan===1){
    if(constructionUI.page===0)return pageConstruction(1);
    const c=config();
    if(obstacleModele(c))return pageConstruction(1);
    const questions=questionsModele(c,form.elements.mode.value,langageModele);
    if(constructionUI.page<questions.length-1){
      const invalide=[...form.elements].find(e=>e.closest('#modele-direct')&&e.getClientRects().length&&e.willValidate&&!e.validity.valid);
      if(invalide){invalide.reportValidity();return;}
      if(questions[constructionUI.page].id==='architecture'&&c.construction_int4?.ajout){
        const a=c.construction_int4.ajout;
        if(a.top_k>a.experts||c.layers>128||c.etages>32){
          message(Error(langageModele('Vérifie le Top-K (au plus le nombre d’experts), les couches (128 maximum) et les étages (32 maximum).','Check Top-K (at most the expert count), layers (128 maximum) and stages (32 maximum).')));return;
        }
      }
      return pageConstruction(constructionUI.page+1);
    }
    constructionUI.validation=cleConstruction(c);message('');
  }
  naviguerFormation(ordrePlan[ordrePlan.indexOf(pagePlan)+1]);
};
form.onsubmit=e=>e.preventDefault();
function afficherPlan({c,b,profils,placement,params,actifs,tokens,tokensParPhase,cycle,cycleSft,corpusSft,sft,duree,prix,vram,alertes}){
  const g=objectifsPlan(),base=c.mode==='nouveau'?null:b;
  const strategie=c.construction_int4?(c.construction_int4.ajout?'Ajout de E':'Entraîner E')+c.construction_int4.actif+' · '+(c.precision_experts||'int4').toUpperCase()+(c.paliers?' · parcours RoPE':''):c.paliers?'Extension '+(c.precision_experts||'int4').toUpperCase()+' · '+n(c.paliers.length)+' palier(s) vers '+n(c.contexte)+' tokens':form.elements.mode.selectedOptions[0]?.textContent||'';
  const donnees=c.hf_dataset||c.train_file||c.data;
  const local=sft&&demandePasSft(c);
  const etatMesure=local&&mesurePasSft.cle===JSON.stringify(local)?mesurePasSft:null;
  const echec=etatMesure&&!etatMesure.encours&&!corpusSft&&etatMesure.etat;
  const inconnu=(cycleSft||local)&&!corpusSft;
  const budget=echec?'Corpus à corriger':inconnu?'À analyser':n(tokens)+' tokens';
  const adaptation=sft&&!c.geler_llm;
  const suggestion=$('suggerer-source');
  const cibleSuggestion=adaptation?$('preparation-supervisee'):$('donnees-libres');
  if(suggestion.parentElement!==cibleSuggestion){
    if(adaptation)cibleSuggestion.querySelector('summary').after(suggestion);
    else $('conseil-corpus').after(suggestion);
  }
  suggestion.hidden=c.vision||Boolean(c.mode==='resume'&&base?.cycle_rejeu);
  suggestion.textContent=adaptation?'Sélectionner le profil SFT conseillé':'Appliquer le mélange conseillé';
  suggestion.onclick=()=>{
    if(adaptation){
      $('corpus-sft-profil').value=g.profil;
      $('corpus-sft-profil').onchange();
      $('preparer-sft').focus();
    }else{
      melangeConseille();
    }
  };
  $('melange-brut').hidden=adaptation;
  $('eff-options').hidden=adaptation;
  $('corpus-confirme').querySelector('h3').hidden=adaptation;
  $('corpus-confirme').querySelector('p').hidden=adaptation;
  $('preparation-supervisee').hidden=!adaptation||c.vision;
  const proposition=$('passage-recommande');
  const batchPropose=corpusSft?Math.min(c.batch,corpusSft.fenetres):0;
  proposition.hidden=$('sft-auto').checked||!adaptation||!batchPropose||cycleSft||c.mode!=='finetune';
  if(!proposition.hidden){
    const pas=Math.ceil(corpusSft.fenetres/batchPropose);
    proposition.textContent='Prévoir un passage · batch '+batchPropose+' · '+n(pas)+' pas';
    proposition.onclick=()=>{
      form.elements.batch.value=batchPropose;form.elements.pas.value=pas;
      $('pas-sft-passage').value='1';estimer();
    };
  }
  const sourcePlan=c.recits!=null?'Récits · fichiers locaux · '+c.recits+' % de scènes construites':donnees||'Aucune source sélectionnée';
  const resume=c.reprise_pages&&c.stockage!=='standard'?'['+(c.precision_experts||'int4').toUpperCase()+'] '+c.reprise_pages:base?nomCourt(base):c.mode==='nouveau'?'Poids neufs':'Base à choisir';
  const lignes=items=>'<dl class="stats">'+items.map(([t,d])=>'<div><dt>'+esc(t)+'</dt><dd>'+esc(d)+'</dd></div>').join('')+'</dl>';
  const graphe=profils.map((p,i)=>'<span title="Étage '+i+' · '+p.couches+' couches" style="flex:'+p.couches+'">'+(profils.length<=8?'E'+i:'')+'</span>').join('');
  htmlSiChange($('vue-plan'),'<p class="hint">'+esc(resume)+'</p><div class="schema-etages" aria-hidden="true">'+graphe+'</div><p class="hint">'+n(c.layers)+' couches · '+n(c.etages)+' étages · '+n(c.contexte)+' tokens de contexte</p>'+
    lignes([['Paramètres',n(params/1e6)+' M'],['Actifs par token',n(actifs/1e6)+' M'],['Volume estimé',budget],c.device==='cpu'?['Calcul','CPU']:['Mémoire GPU',gio(vram)]])+
    '<p class="hint">Les poids actifs indiquent le calcul par token. La réussite sur une tâche se mesure sur des exemples inédits.</p>');
  const supervision=!adaptation?'Le pré-entraînement apprend à prédire la suite du texte.':corpusSft?.exemples!=null?
    'Format conversationnel reconnu. La perte porte sur les réponses de l’assistant et la fin des échanges.':corpusSft?
    'Texte brut détecté. La perte porte sur tout le texte. Pour travailler les consignes, fournis des échanges Human / Assistant.':
    'Le SFT adapte les poids de la base aux réponses montrées. Le masquage des consignes dépend du format réel du corpus.';
  const lecture=c.geler_llm?'Seul le projecteur visuel apprend. Le modèle de langue reste gelé.':supervision;
  const aligne=objectifs.has('raisonnement')&&adaptation;
  const attendu=c.geler_llm?'Vérifie la compréhension d’images sur des exemples absents du corpus.':
    corpusSft?.profil==='fr-code-raisonnement'?'Exercices de dialogue court, de Python simple et de raisonnement. Évalue les trois domaines séparément.':
    corpusSft?.profil==='fr-texte-raisonnement'?'Ce mélange travaille le dialogue en français, les horaires, les stocks et les relations d’ordre.':
    corpusSft?.profil==='fr-raisonnement'?
    'Le corpus entraîne trois tâches précises en français, les stocks, les horaires et les relations d’ordre. Il ne couvre ni les preuves générales ni les dialogues longs.':
    corpusSft?.profil==='fr-texte'?'Les échanges courts en français ciblent les réponses brèves. Teste les relances séparément.':
    corpusSft?.profil==='fr-code'?'Le corpus mélange instructions françaises et code. Vérifie les deux domaines après adaptation.':
    corpusSft?.profil==='fr-court'?'Ce corpus privilégie des échanges courts et des fonctions Python simples.':
    adaptation?'Examine quelques réponses du corpus pour vérifier que leur style et leur contenu correspondent au but choisi.':g.socle;
  htmlSiChange($('conseil-corpus'),'<b>'+g.titre+'</b><p>'+esc(lecture)+'</p><p>'+esc(adaptation?g.sft:g.socle)+'</p>'+
    (aligne?'<details><summary>Exemple et contrôle de généralisation</summary><p>Une séance commence à 9 h 45 et dure 35 minutes. Fin à 10 h 20. Vérifie ensuite le problème inverse en donnant l’heure de fin et la durée. Le profil local entraîne trois familles simples et ne démontre pas un raisonnement général.</p></details>':''));
  const passages=corpusSft?.fenetres?c.pas*c.batch/corpusSft.fenetres:null;
  const cible=corpusSft?.tokens_supervises;
  const mesure=cible!=null?n(cible)+' tokens de réponse et de fin sur '+n(corpusSft.tokens)+' par passage ('+n(100*cible/corpusSft.tokens)+' %).':'';
  const volume=c.paliers?n(c.pas)+' pas calculés pour '+n(c.paliers.length)+' palier(s). Le batch affiché est celui du dernier palier. Modifie le nombre de parcours dans Modèle.':echec?echec+' Vérifie le tokenizer et la longueur des consignes.':etatMesure?.encours?'Analyse du corpus en cours…':passages!=null?n(passages)+' passage(s) estimé(s)'+(cycle?' par étage':'')+'. '+mesure:adaptation?'Analyse le corpus local pour estimer les passages et contrôler la troncature.':!$('budget-flux').hidden?$('origine-volume').dataset.resume+' L’arrêt dépend du nombre de pas.':'Le volume dépend du batch, du contexte, du remplissage et des pas.';
  const barre=cible==null?'':'<div class="meter"><div style="width:'+100*cible/corpusSft.tokens+'%"></div></div><small class="hint">En vert, les tokens supervisés. Le reste fournit le contexte.</small>';
  htmlSiChange($('budget-guide'),'<b>'+budget+'</b><p>'+esc(volume)+'</p>'+barre+'<p>'+esc(c.paliers?'Les mesures de rappel apparaissent dans le journal après chaque palier si la sonde est activée.':adaptation?'Compare la validation et les réponses après un premier passage. Si la qualité baisse, garde le meilleur checkpoint et vérifie les exemples.':'Surveille les bits par octet (BPB) sur une validation fixe. Une baisse indique une meilleure prédiction du texte.')+'</p>');
  if(pagePlan!==4)return;
  texteSiChange($('bilan-automatismes'),(c.stockage!=='standard'?$('impact-int4').textContent+' '+(c.stockage==='ram'?'Sauvegarde toutes les '+n(c.sauvegarde_minutes)+' min en fin de paquet, puis à l’arrêt. ':'Sauvegarde après chaque paquet. '):cycle?'Consolidation · '+$('impact-consolidation').textContent+' ':'')+'Contrôleur · '+$('impact-controleur').textContent);
  const manques=[];
  if(!donnees.trim())manques.push('Choisis une source à l’étape Données.');
  if(c.mode!=='nouveau'&&!base)manques.push('Choisis une base à l’étape Modèle.');
  if(cycleSft&&inconnu)manques.push('Analyse le corpus à l’étape Budget pour calculer les pas du cycle SFT.');
  if(corpusSft?.tronques)manques.push(n(corpusSft.tronques)+' échanges tronqués. Vérifie que la réponse finale est conservée.');
  if(corpusSft?.ignorees)manques.push(n(corpusSft.ignorees)+' exemples ou fenêtres ignorés au comptage.');
  $('alerte-relecture').hidden=!(passages>2);
  if(passages>2)$('relectures-prevues').textContent=n(passages)+' ×';
  if(passages>2)manques.push('Ce budget répète beaucoup les mêmes données. Compare un passage plus court et surveille les réponses mémorisées.');
  if(corpusSft&&corpusSft.exemples==null)manques.push('Le texte brut entraîne aussi les consignes. Vérifie le format avant de lancer un SFT conversationnel.');
  if(adaptation&&!corpusSft)manques.push('La proportion de réponses supervisées reste inconnue.');
  if(aligne&&!corpusSft?.profil?.endsWith('-raisonnement'))manques.push('Contrôle la présence de problèmes, de solutions correctes et de variantes inédites dans le corpus choisi.');
  if(objectifs.has('python')&&!(adaptation?/fr-(code|court)/.test(corpusSft?.profil||''):/python|codeparrot/i.test(donnees)))
    manques.push('Vérifie que la source retenue contient des exemples Python.');
  if(objectifs.size>1&&adaptation&&corpusSft?.profil==='fr-raisonnement')
    manques.push('Ce corpus ne contient que des problèmes. Utilise le profil combiné pour travailler aussi les autres compétences.');
  if(objectifs.has('raisonnement')&&!adaptation&&!/gsm8k|openmathinstruct/i.test(donnees))manques.push('Vérifie que la source contient des problèmes résolus. Le choix de l’objectif seul ne modifie pas les données.');
  const scores=mesuresPlan?.find(m=>m.id===base?.id)?.profils?.complet?.domaines;
  const domaines=g.domaines;
  const reference=!base?'Enregistre une première mesure dès le premier checkpoint.':!mesuresPlan?'Recherche des audits…':scores?
    domaines.map(d=>d+' · '+n(scores[d]?.score)+' / 100').join(' · ')+' sur la base, protocole complet.':'Aucun score complet disponible pour cette version de la base.';
  $('audit-plan').hidden=!base;
  $('audit-plan').onclick=()=>{
    auditVue.domaine=g.domaines[0];$('audit-profil').value='complet';
    if($('models').value!==base.id){$('models').value=base.id;$('models').onchange();}
    auditVue.modele=null;
  };
  htmlSiChange($('bilan-plan'),'<div class="guide"><b>'+g.titre+'</b><p>'+esc(lecture)+'</p><p>'+esc(attendu)+'</p></div>'+
    lignes([['Stratégie',strategie],...efficacite.lignes(c),...(c.experience?[['Expérience','1 832 lots figés · 128 fenêtres de validation']]:[]),['Correction',c.profondeur===1?'Locale':c.profondeur===0?'Globale':'Groupes de '+c.profondeur+(c.rotation?' · décalés':'')],['Base',resume],['Exécution',c.construction_int4?.ajout?$('ajout-phase').textContent:placement?(placement.mode==='pagine'?'Global paginé · un étage à la fois':'Global résident · tous les étages'):c.stockage!=='standard'?'Un étage après l’autre par paquet':$('etage-actif').selectedOptions[0]?.textContent],['Accélération GPU',$('kernel-mode').selectedOptions[0].textContent+(c.kernels.ordonnanceur?' · préchargement adaptatif':'')],['Stockage',c.stockage==='standard'?'Standard':$('stockage').selectedOptions[0].textContent+' · '+(c.reprise_pages||'nouveau')],['Optimiseur',c.stockage!=='standard'?'Lion '+(c.precision_experts||'int4').toUpperCase()+' + AdamW':form.elements.moteur.selectedOptions[0].textContent+(c.adam8bit?' · AdamW 8 bits':'')],['Attention',$('bilan-long').textContent],['Fenêtres par étage',c.attention_config.fenetres?.join(' / ')||'Complète'],['Pages distantes',c.attention_config.distantes?.join(' / ')||'Aucune'],['Source',sourcePlan],...(c.collectif?[['Arbitre',(c.collectif.contextuel?'Statistique + contextuel D'+c.collectif.dimension+' · ':'Statistique · ')+c.collectif.k+' candidats · '+(c.collectif.memoire?'mémoire active':'vote sans retour')+(c.collectif.continu?' · continu sur '+c.device+' · '+n(c.collectif.positions)+' positions/pas':' · calibration CPU tous les 500 pas et à la fin')]]:[]),...(c.atelier_corpus?[['Fenêtres',c.atelier_corpus.packing?'Textes regroupés · EOS':'Un seul document par fenêtre'],['Répartition',c.atelier_corpus.unite+' · '+Object.keys(c.atelier_corpus.etages).length+' recettes spécifiques'],['Langue',c.atelier_corpus.langue]]:[]),['Graine aléatoire',String(c.seed)],['Batch',n(c.batch)],['Pas'+(cycle?' par étage':''),inconnu?'À calculer':n(c.pas)],['Volume estimé',budget],...(cycle? [['Lecture du corpus',inconnu?'À calculer':n(c.cycle_memes_lots||cycleSft?tokensParPhase:tokens)+' tokens']]:[]),['Durée estimée',inconnu?'À calculer':duree],['Hypothèse de débit',c.stockage!=='standard'&&!(+$('reference').value>0)?'À mesurer sur ce volume':debitPrevisionnel(comparaisonPretrain(c,actifs)?.reference).origine],['Coût estimé',inconnu?'À calculer':prix]])+
    '<h3>Points à vérifier</h3><p>'+esc(volume)+'</p><ul class="warnings">'+[...new Set([...manques,...alertes])].map(a=>'<li>'+esc(a)+'</li>').join('')+'</ul>'+
    '<h3>Comment mesurer le résultat ?</h3><p>'+esc(reference)+'</p><p>'+esc(g.test)+'</p><p class="hint">Compare la base et le modèle obtenu avec le même audit complet, puis vérifie aussi le français et le suivi des consignes. L’audit ne contient que cinq tâches par domaine, répétées avec trois graines.</p>');
}

const mesuresCompetences=installerCompetences();
const assistantGuide=creerAssistantGuide();
navigation();source('hf');actualiserEtagesActifs();choisirBut();allerEtape(0,false);
const dossierSession=sessionStorage.getItem('synchro.corpus.local');
if(dossierSession)utiliserDossier(dossierSession);
api('contexte').then(c=>{
  contexteHote=c;planChat();
  if(!c.melange_v2){
    $('graine-generation').disabled=true;
    $('graine-generation').value=123;
    $('graine-explication').textContent='Ce serveur utilise la graine fixe 123. Redémarre le Studio après le run pour débloquer le tirage aléatoire.';
    $('corpus-legacy-server').hidden=false;
    $('corpus-recycle').disabled=true;
  }
  afficherContexteMachine();
}).catch(message);
Promise.all([chargerProfils().then(p=>{presets=p;filtrerPresets();estimer();
  const profil=new URLSearchParams(location.search).get('profil');
  if(profil&&(!location.hash||location.hash==='#train')&&[...choixPreset.options].some(o=>o.value===profil)){
    choixPreset.value=profil;
    actualiserFichePreset();
    allerEtape(1);
  }
}),poll()]).catch(message);
setInterval(poll,2000);

installerSondesDomaines('banc');
