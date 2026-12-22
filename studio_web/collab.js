'use strict';
(() => {
  const $ = (id) => document.getElementById(id);

  let projetCourant = null;
  let jetonContributeur = '';
  let serveurContributeur = '';
  let lotImporte = null;
  let battement = null;

  function afficherEtat(cible, texte, erreur) {
    const element = $(cible);
    if (!element) return;
    element.textContent = texte;
    element.className = erreur ? 'hint erreur' : 'hint';
  }

  async function requete(url, options = {}) {
    const reponse = await fetch(url, {redirect:"error",...options});
    const corps = await reponse.json().catch(() => null);
    if (!reponse.ok) throw new Error((corps && corps.detail) || `Erreur ${reponse.status}`);
    return corps;
  }

  const racine = '/api/collab';
  const json = (payload, headers={}) => ({method:'POST', headers:{'Content-Type':'application/json',...headers}, body:JSON.stringify(payload)});
  const sauver = (k,v) => sessionStorage.setItem('synchro.collab.'+k,JSON.stringify(v));
  const lire = (k) => JSON.parse(sessionStorage.getItem('synchro.collab.'+k)||'[]');
  let invitations = lire('invitations'), engagements = lire('lots'), courant = null;
  let catalogue = [], selection = '', filtre = 'tous', revision = 0, enCalcul = false;
  const types = {fabrique_corpus:'Corpus',etage_int4:'Modèle',evaluation:'Évaluation'};
  const statuts = {reservee:'Réservé',terminee:'Remis',integree:'Intégré',disponible:'Disponible'};
  const cleProjet = p => p.url+'#'+p.identite.projet_id;
  const entete = p => ({Authorization:'Bearer '+p.jeton,...(p.cle?{'X-Reservation':p.cle}:{})});
  const formater = valeur => Number(valeur).toLocaleString('fr-FR');
  function info(texte, erreur=false) {
    $('co-info').hidden=!texte;
    $('co-info').textContent=texte;
    $('co-info').classList.toggle('erreur',erreur);
  }
  function erreur(e) {info(e.message,true);$('co-info').scrollIntoView({block:'nearest'});}
  function action(id,fn) {
    $(id).onclick=async e=>{
      e.preventDefault();
      try {await fn();}catch(e){erreur(e);}
    };
  }
  function detail(t) {
    const p=t.params;
    if(p.tour)return tr('Tour ','Round ')+p.tour+' · E'+p.etage+' · '+p.machine+' · '+formater(p.pas)+tr(' pas',' steps');
    if(t.type==='etage_int4') return 'Étage E'+p.etage+' · '+formater(p.pas)+' pas · batch '+p.batch;
    if(t.type==='evaluation') return p.etape_ou_branche+' · '+p.profil_audit+' · '+p.graines.length+' graine(s)';
    return p.projet+' · '+Object.entries(p.plages).map(([src,[a,b]])=>
      'source '+src+' · lignes '+formater(a+1)+' à '+formater(b)).join(' / ');
  }
  function titre(p) {
    const libres=p.taches.filter(t=>t.statut==='disponible');
    return [Object.keys(types).map(type=>{
      const nb=libres.filter(t=>t.type===type).length;
      return nb?types[type]+' · '+nb:'';
    }).filter(Boolean).join('     ') || (p.taches.length?'Aucun lot libre':'En préparation'), libres.length];
  }
  function dessiner() {
    const visibles=catalogue.filter(p=>filtre==='tous'||p.taches.some(t=>t.statut==='disponible'&&t.type===filtre));
    if(!visibles.some(p=>cleProjet(p)===selection)) selection=visibles.length?cleProjet(visibles[0]):'';
    $('co-catalogue').innerHTML=visibles.map(p=>{
      const [texte,nb]=titre(p);
      return '<button class="co-carte" data-projet="'+esc(cleProjet(p))+'" aria-pressed="'+(selection===cleProjet(p))+'">'+
        '<small>'+(p.local?'Ce Studio':'Invitation')+' · '+(p.identite.etages?p.identite.etages+' étages':'Sans modèle')+'</small>'+
        '<strong>'+esc(p.identite.nom)+'</strong><span class="'+(nb?'co-libre':'')+'">'+esc(texte)+'</span></button>';
    }).join('') || (filtre==='tous'?'<div class="co-vide"><strong>Commence une collaboration</strong><p>Crée un projet pour répartir des textes, même sans modèle. Tu as reçu une invitation ? Ouvre-la pour voir les lots proposés.</p><button data-debut>Créer mon premier projet</button></div>':'<p class="co-note">Aucun lot disponible pour ce filtre.</p>');
    const p=visibles.find(p=>cleProjet(p)===selection);
    $('co-lots').hidden=!p;
    if(p){
      $('co-projet').textContent=p.identite.nom;
      $('co-gerer').hidden=!p.local;
      $('co-description').textContent=p.identite.relay?tr('Saisis ton pseudo dans Ma participation. Réserve ton étage, charge le kit et renvoie le résultat après le calcul.','Enter your nickname under My participation. Claim your stage, load the kit and return the result after training.'):p.identite.description||'Choisis le travail qui te convient.';
      $('co-offres').innerHTML=p.taches.filter(t=>filtre==='tous'||t.type===filtre).map(t=>
        '<div class="co-ligne"><div><small>'+types[t.type]+' · '+esc(t.id)+'</small><strong>'+esc(detail(t))+'</strong></div>'+
        (t.statut==='disponible'&&t.params.machine&&t.params.machine!==$('collab-pseudo').value.trim()?'<span>'+tr('Attribué à ','Assigned to ')+esc(t.params.machine)+'</span>':
        t.statut==='disponible'?'<button class="primary" data-reserver="'+esc(t.id)+'">Réserver</button>':
        '<span>'+statuts[t.statut]+(t.contributeur?' · '+esc(t.contributeur):'')+'</span>')+'</div>'
      ).join('') || '<p class="co-note">Aucun lot publié.'+(p.local?' Ouvre Gérer pour répartir le travail.':'')+'</p>';
    }
    $('co-mes-lots').innerHTML=engagements.map((r,i)=>
      '<div class="co-note"><small>'+esc(r.nom)+' · '+esc(r.pseudo)+'</small><strong>'+esc(r.detail)+'</strong>'+
      '<p>Réservé jusqu’au '+new Date(r.ttl*1000).toLocaleString('fr-FR',{day:'numeric',month:'short',hour:'2-digit',minute:'2-digit'})+'</p>'+
      '<div class="actions"><button data-kit="'+i+'">Charger le kit</button><button data-liberer="'+i+'">Libérer</button></div></div>'
    ).join('')||'<p class="co-note">Aucun lot réservé pour le moment.</p>';
  }
  async function actualiser() {
    const tour=++revision;
    const locaux=await requete(racine+'/projets');
    const distants=await Promise.allSettled(invitations.map(async inv=>{
      const [vue]=await requete(inv.url+racine+'/projets',{headers:entete(inv),signal:AbortSignal.timeout(8000)});
      return {...vue,...inv};
    }));
    if(tour!==revision)return;
    catalogue=locaux.map(v=>({...v,url:location.origin,local:true}));
    for(const d of distants)if(d.status==='fulfilled'&&!catalogue.some(p=>cleProjet(p)===cleProjet(d.value)))catalogue.push(d.value);
    if(distants.some(d=>d.status==='rejected'))info('Un Studio invité est indisponible. Vérifie le tunnel et le jeton.',true);
    engagements=engagements.filter(r=>{
      const p=catalogue.find(v=>cleProjet(v)===r.projet);
      if(!p)return true;
      const t=p.taches.find(t=>t.id===r.id);
      if(t?.statut!=='reservee'||t.contributeur!==r.pseudo)return false;
      r.ttl=t.ttl;return true;
    });
    sauver('lots',engagements);
    dessiner();
    const local=catalogue.find(v=>v.local&&v.identite.projet_id===projetCourant);
    if(local) afficherTableau(local);
  }
  const tr=(fr,en)=>document.documentElement.lang==='en'?en:fr;
  let projetRelay='', phase=0, simulation=null, occupe=false;
  function mesureRelay(m){
    if(!m?.step)return '';
    return tr('Pas ','Step ')+m.step+' / '+m.objectif+(m.validation_bpb!=null?' · BPB '+m.validation_bpb.toFixed(3):'')+
      (m.secondes>0?' · '+Math.round(m.tokens_paquet/m.secondes)+' tok/s':'')+
      (m.pic_gpu?' · '+Math.round(m.pic_gpu/2**20)+' MiB':'');
  }
  function relay(p){
    const zone=$('relay'), id=p.identite.projet_id, r=p.identite.relay;
    const api=(action,data={})=>requete(racine+'/projets/'+id+'/relay',json({...data,action}));
    const simple=!r;
    $('co-modele').hidden=!!r;
    const choixMode=$('relay-mode'), mode=$('relay-kind');
    const eligible=simple&&p.identite.etages>=2&&!p.taches.length;
    mode.hidden=!eligible;
    if(choixMode.dataset.id!==id){choixMode.dataset.id=id;choixMode.value='relay';}
    mode.querySelector('span').textContent=tr('Comment répartir le travail ?','How do you want to split the work?');
    choixMode.options[0].textContent=tr('Synchro Relay · chacun change d’étage','Synchro Relay · rotate stage assignments');
    choixMode.options[1].textContent=tr('Lots indépendants · je choisis chaque tâche','Independent jobs · choose each task');
    choixMode.onchange=()=>relay(p);
    const manuel=simple&&(!eligible||choixMode.value==='manual');
    $('collab-form-lot').hidden=!manuel;
    $('manuel-titre').hidden=!manuel;
    $('collab-integrer').parentElement.hidden=!manuel;
    $('collab-tableau').hidden=!simple;
    zone.hidden=manuel;
    if(zone.hidden){
      if(simple&&p.identite.etages===1){
        zone.hidden=false;
        zone.textContent=tr('Relay attend deux étages ou plus. Ajoute d’abord E1 dans l’atelier.','Relay needs at least two stages. Add E1 in the workshop first.');
        projetRelay='';
      }
      return;
    }
    const lang=document.documentElement.lang;
    const t=tr, num=n=>n.toLocaleString(lang);
    const fmt=n=>(n/2**20).toLocaleString(lang,{maximumFractionDigits:1})+t(' Mio',' MiB');
    if(projetRelay!==id){
      projetRelay=id;phase=0;simulation=null;occupe=false;
      zone.replaceChildren();
    }
    const titres=[t('Équipe','Team'),t('Travail','Work'),t('Vérifier','Review'),t('Retours','Returns'),t('Consolider','Align')];
    const recu=p.taches.filter(x=>['terminee','integree'].includes(x.statut)).length;
    if(r)phase=recu===p.taches.length?4:3;
    const active=phase;
    const bouton=(k,v)=>'<button type="button" class="primary" data-relay="'+k+'">'+v+'</button>';
    const cartes=o=>'<div class="relay-grid">'+o.affectations.map((nom,i)=>{
      const lot=p.taches.find(x=>x.params.etage===i);
      const statut=lot?({disponible:t('À réserver','To claim'),reservee:t('Réservé','Claimed'),terminee:t('Reçu','Received'),integree:t('Assemblé','Merged')})[lot.statut]:'';
      return '<div><b>E'+i+' · '+esc(nom)+'</b><br>'+statut+(lot?.statut==='disponible'?'<button type="button" data-relay="replace" data-id="'+esc(lot.id)+'">'+t('Remplacer','Reassign')+'</button>':'')+'<small>'+t('Tour suivant · ','Next round · ')+esc(o.suivant[i])+'</small></div>';
    }).join('')+'</div>';
    const bilan=o=>cartes(o)+'<p>'+o.pas+tr(' pas par étage · batch ',' steps per stage · batch ')+o.batch+' · '+o.consolidation+tr(' pas globaux',' global steps')+'</p><p>'+num(o.positions)+t(' positions maximum, répétitions comprises. Chaque kit inclut la base complète (',' positions at most, including repeats. Each kit includes the full base (')+fmt(o.octets_base)+t(') et le corpus. Volume brut des bases pour tous les lots · ',') and corpus. Raw model data for all kits · ')+fmt(o.octets_base*o.affectations.length)+'</p>';
    if(!zone.firstChild||zone.dataset.lang!==lang||zone.dataset.round!==String(r?.tour)){
      const valeurs=Object.fromEntries([...zone.querySelectorAll('input')].map(e=>[e.id,e.value]));
      zone.dataset.lang=lang;zone.dataset.round=String(r?.tour);
      zone.innerHTML='<h3>Synchro Relay · '+esc(p.identite.precision.toUpperCase())+' · '+p.identite.etages+t(' étages',' stages')+'</h3><div id="relay-nav"></div>'+
        '<div id="relay-team"><p>'+t('Comme dans une équipe de relais, chacun travaille sur sa partie du même modèle. Au tour suivant, chacun change d’étage.','Like a relay team, everyone works on a part of the same model. Each participant changes stages next round.')+'</p>'+
        '<label>'+t('Pseudos des participants, séparés par des virgules','Participant names, separated by commas')+'<input id="relay-names" placeholder="Alice, Bob"></label><p class="hint">'+t('De 2 à ','From 2 to ')+p.identite.etages+t(' participants. Utilise le pseudo exact de chaque machine. Avec plus d’étages que de participants, certains reçoivent plusieurs lots.',' participants. Use each machine’s exact nickname. Some people get multiple assignments if there are more stages than people.')+'</p>'+bouton('team',t('Préparer les lots','Prepare assignments'))+'</div>'+
        '<div id="relay-work"><label>'+t('Corpus de la Fabrique','Corpus Factory dataset')+'<select id="relay-choice"><option value="">'+t('Dossier local ou archive','Local folder or archive')+'</option></select></label><label>'+t('Dossier ou archive .tar.gz','Folder or .tar.gz archive')+'<input id="relay-archive" placeholder="…/corpus.tar.gz"></label><p>'+t('Tous les participants reçoivent train.txt et validation.txt. Ne partage que des textes et des poids que tu peux distribuer.','Everyone receives train.txt and validation.txt. Only share texts and weights you may distribute.')+'</p><div class="fields">'+
        [['steps',t('Pas par étage','Steps per stage'),100],['batch',t('Batch commun','Shared batch'),1],['global',t('Pas de consolidation','Alignment steps'),10]].map(([k,label,v])=>'<label>'+label+'<input type="number" min="1" id="relay-'+k+'" value="'+v+'"></label>').join('')+'</div><p class="hint">'+t('Commence par un tour court. Un petit batch ménage la carte la plus limitée. Plus de pas locaux espacent les échanges mais les étages risquent de diverger. La consolidation les réajuste ensemble.','Start with a short round. A small batch helps the smallest GPU. More local steps reduce transfer frequency but stages may drift apart. Alignment tunes them together.')+'</p>'+bouton('back',t('Retour','Back'))+' '+bouton('preview',t('Simuler le tour','Preview round'))+'</div>'+
        '<div id="relay-review"></div><div id="relay-live"></div><div id="relay-final"><label>'+t('Calcul de la consolidation','Alignment device')+'<select id="relay-device"></select></label><p>'+t('Sur cette machine, la correction remonte du dernier étage au premier. Le GPU charge un étage à la fois. La base initiale reste intacte.','On this machine, gradients flow from the last stage to the first. The GPU loads one stage at a time. The original base stays intact.')+'</p>'+bouton('align',t('Assembler et consolider','Merge and align'))+'</div><p role="status" id="relay-msg"></p>';
      for(const [k,v] of Object.entries(valeurs))$(k).value=v;
      const choix=$('relay-choice');
      choix.onchange=()=>$('relay-archive').parentElement.hidden=!!choix.value;
      if(!r)requete('/api/corpus/bibliotheque').then(x=>{
        for(const v of x.exports)choix.add(new Option(v.export,v.export));
      }).catch(()=>{});
      const gpu=$('collab-gpu');
      $('relay-device').innerHTML=gpu.innerHTML;
      $('relay-device').value=gpu.value;
    }
    $('relay-nav').innerHTML=titres.map((s,i)=>'<span '+(active===i?'aria-current="step"':'')+'>'+(i+1)+' · '+s+'</span>').join('');
    for(const [i,k] of ['team','work','review'].entries())$('relay-'+k).hidden=active!==i;
    $('relay-final').hidden=active!==4||r?.fini;
    if(active===2)$('relay-review').innerHTML=bilan(simulation)+t('Vérifie les affectations avant de partager les kits.','Check the assignments before sharing kits.')+'<p>'+bouton('back',t('Modifier','Edit'))+' '+bouton('open',t('Ouvrir le premier tour','Open first round'))+'</p>';
    if(r){
      $('relay-live').innerHTML='<b>'+t('Tour ','Round ')+r.tour+' · '+recu+' / '+p.taches.length+t(' étages reçus',' stages received')+'</b><progress style="width:100%" value="'+recu+'" max="'+p.taches.length+'"></progress>'+bilan(r)+'<p class="hint">'+t('Corpus par kit · ','Corpus per kit · ')+fmt(r.octets_archive)+'</p>'+
        (active===3?t('Partage l’invitation en privé. Chaque personne réserve son étage, charge le kit, lance le calcul puis envoie son résultat.','Share the invitation privately. Each person claims their stage, loads the kit, runs it and returns the result.'):'')+
        (r.fini?'<p>'+t('Modèle consolidé. Vérifie sa qualité avant de relancer la rotation.','Model aligned. Check its quality before rotating again.')+'</p>'+bouton('next',t('Ouvrir le tour ','Open round ')+(r.tour+1)):'');
      if(active===4&&!occupe)api('etat').then(async e=>{
        const j=e.job?await requete('/api/jobs/'+e.job):null;
        if(projetRelay!==id||occupe||zone.dataset.round!==String(r.tour))return;
        $('relay-msg').textContent=(e.sortie?mesureRelay(r.mesures)+' · '+e.sortie:'')||j?.erreur||(j?.mesures?mesureRelay(j.mesures):j?.progression||j?.etat||'');
        zone.querySelector('[data-relay="align"]').disabled=['En cours','En attente'].includes(j?.etat);
      }).catch(erreur);
    }
    zone.onclick=async ev=>{
      const k=ev.target.dataset.relay;
      if(!k||occupe)return;
      const noms=$('relay-names').value.split(',').map(s=>s.trim());
      const opts={export:$('relay-choice').value,machines:noms.join(','),archive:$('relay-archive').value.trim(),pas:+$('relay-steps').value,batch:+$('relay-batch').value,global:+$('relay-global').value};
      const msg=$('relay-msg');msg.textContent='';occupe=true;ev.target.disabled=true;
      try{
        if(k==='team'){
          if(noms.some(s=>!s)||new Set(noms).size!==noms.length||noms.length<2||noms.length>p.identite.etages)throw Error(t('Vérifie le nombre de pseudos et les doublons.','Check the number of participants and duplicate names.'));
          phase=1;
        }else if(k==='back')phase--;
        else if(k==='preview'){
          if(!opts.export&&!opts.archive)throw Error(t('Choisis un corpus.','Choose a dataset.'));
          if(![opts.batch,opts.pas,opts.global].every(v=>Number.isInteger(v)&&v>0))throw Error(t('Entre des nombres entiers positifs.','Enter positive whole numbers.'));
          const plan=await api('simuler',opts);
          if(projetRelay!==id)return;
          simulation=plan;phase=2;
        }else{
          msg.textContent=t('Vérification en cours…','Checking…');
          if(k==='replace'){
            const nom=prompt(t('Pseudo du remplaçant pour ce tour uniquement','Replacement nickname for this round only'));
            if(!nom){msg.textContent='';return;}
            await api('remplacer',{tour:r.tour,nom,tid:ev.target.dataset.id});
          }else if(k==='align')await api('consolider',{tour:r.tour,device:$('relay-device').value});
          else await api('ouvrir',k==='next'?{tour:r.tour}:opts);
          occupe=false;msg.textContent='';await actualiser();return;
        }
        relay(p);
      }catch(e){msg.textContent=e.message;}
      finally{occupe=false;ev.target.disabled=false;}
    };
  }
  function afficherTableau(p) {
    relay(p);
    window.synchroHub.prepare(p);
    $('collab-tableau').innerHTML=p.taches.map(t=>'<div class="co-ligne"><div><small>'+types[t.type]+'</small>'+esc(detail(t))+'</div><span>'+statuts[t.statut]+' '+esc(t.contributeur||'')+'</span></div>').join('');
    const etages=p.identite.etages||0;
    const avant=$('collab-etage').value;
    $('collab-etage').replaceChildren();
    for(let i=0;i<etages;i++)if(!p.taches.some(t=>t.type==='etage_int4'&&t.params.etage===i))
      $('collab-etage').add(new Option('E'+i,i));
    if([...$('collab-etage').options].some(opt=>opt.value===avant))$('collab-etage').value=avant;
    const option=$('collab-type-lot').querySelector('[value="etage_int4"]');
    option.disabled=!$('collab-etage').options.length;
    if(option.disabled&&$('collab-type-lot').value==='etage_int4')$('collab-type-lot').value='fabrique_corpus';
    $('co-attacher').hidden=!!p.identite.empreinte_base;
    $('co-modele').textContent=etages?'Base '+(p.identite.precision||'int4').toUpperCase()+' · '+etages+' étages · '+$('collab-etage').options.length+' à proposer.':'';
    if(p.identite.graine!=null)$('collab-seed').value=p.identite.graine;
    afficherChampsLot();
  }
  async function gestion(id,base='') {
    const p=await requete(racine+'/projets/'+id+'/gestion',json({base}));
    if(projetCourant!==id) $('collab-form-lot').reset();
    projetCourant=id;
    $('co-titre').textContent='Gérer · '+p.vue.identite.nom;
    $('collab-coord').hidden=false;
    $('collab-projet').hidden=false;
    $('collab-form-creer').hidden=true;
    $('collab-projet-id').textContent=id;
    $('collab-jeton').textContent=p.jeton;
    $('collab-url').textContent='http://127.0.0.1:7862';
    $('collab-fabrique-projet').value='corpus-'+id;
    $('collab-etat').textContent='';
    $('collab-type-lot').value=p.vue.identite.etages?'etage_int4':'fabrique_corpus';
    selection=location.origin+'#'+id;
    afficherTableau(p.vue);
    $('collab-coord').scrollIntoView({block:'nearest'});
  }
  function filtrer(f) {
    filtre=f;
    for(const b of $('co-filtres').children)b.setAttribute('aria-pressed',String(b.dataset.filtre===f));
    dessiner();
  }
  function majApercu() {
    const total=+$('co-lignes').value, lots=+$('co-nombre').value;
    $('co-apercu').textContent=$('collab-fabrique-plages').value.trim()?'Un seul lot selon tes plages JSON.':
      lots>0&&lots<=total?formater(lots)+' lots de '+formater(Math.floor(total/lots))+(total%lots?' à '+formater(Math.ceil(total/lots)):'')+' lignes. Chaque participant réserve un lot distinct.':'Prévois au moins une ligne par lot.';
  }
  async function reserver(id) {
    const p=catalogue.find(v=>cleProjet(v)===selection);
    const pseudo=$('collab-pseudo').value.trim();
    if(!pseudo){$('collab-pseudo').focus();throw Error('Indique ton pseudo dans Ma participation pour réserver ce lot.');}
    const jeton=p.local?(await requete(racine+'/projets/'+p.identite.projet_id+'/gestion',json({}))).jeton:p.jeton;
    const t=await requete(p.url+racine+'/projets/'+p.identite.projet_id+'/reserver',
      json({tache:id,pseudo,materiel:$('collab-materiel').value.trim(),personnelle:true},entete({jeton})));
    engagements.push({id,type:t.type,base:p.identite.empreinte_base,nom:p.identite.nom,projet:cleProjet(p),url:p.url,jeton,cle:t.cle,pseudo,ttl:t.ttl,detail:detail(t)});
    sauver('lots',engagements);
    info('Lot réservé. Tu peux charger le kit dans Ma participation.');
    await actualiser();
  }
  // Only locally reviewed kits enter this queue. Never auto-start after a reload.
  let file = lire('queue'), volontaire=false, arret=false;
  const trouver = item => engagements.find(r=>r.cle===item.cle);
  function dessinerFile() {
    sauver('queue',file);
    const liste=$('co-queue');
    liste.replaceChildren();
    file.forEach((item,i)=>{
      const li=document.createElement('li'), nom=document.createElement('span');
      nom.setAttribute('translate','no');
      nom.textContent=item.nom+' · '+item.id+' · '+item.gpu+' ';
      const retrait=document.createElement('button');
      retrait.type='button';retrait.textContent='Retirer';retrait.disabled=volontaire;
      retrait.onclick=()=>{file.splice(i,1);dessinerFile();};
      li.append(nom,retrait);liste.append(li);
    });
    $('co-start').disabled=!file.length||volontaire||enCalcul;
    $('co-stop').disabled=!volontaire||arret;
    $('co-add').disabled=volontaire||enCalcul||!courant||file.some(i=>i.cle===courant.cle);
  }
  async function renouveler(r) {
    await requete(r.url+racine+'/taches/'+r.id+'/battement',json({pseudo:r.pseudo},entete(r)));
  }
  function optionsLot(){
    return {dossier:lotImporte.dossier+'/lots/'+lotImporte.lot.tache_id,
      archive:$('collab-archive-locale').value.trim(),juge_local:$('collab-juge').checked,
      gpu:$('collab-gpu').value,batch:+$('collab-batch-local').value||undefined};
  }
  function initFile(){
    dessinerFile();
    if(file.length)$('co-volunteer').open=true;
    action('co-add',()=>{
      if(!courant||!lotImporte||enCalcul||file.some(i=>i.cle===courant.cle))return;
      if(jobLot)throw Error('Envoie le résultat déjà calculé.');
      const options=optionsLot();
      if(lotImporte.lot.type==='etage_int4'&&!lotImporte.lot.params.corpus_inclus&&!options.archive)
        throw Error('Indique le chemin du corpus.');
      file.push({...options,cle:courant.cle,nom:courant.nom,id:courant.id,
        materiel:$('collab-materiel').value.trim()});
      $('co-volunteer').open=true;
      $('collab-execution').hidden=$('collab-lot-info').hidden=true;
      lotImporte=courant=null;
      dessinerFile();
    });
    action('co-stop',()=>{arret=true;dessinerFile();});
    action('co-start',async()=>{
      if(enCalcul||volontaire||!file.length)return;
      volontaire=enCalcul=true;arret=false;
      dessinerFile();
      const etat=$('co-status');
      const total=file.length;
      let timer;
      try{
        while(file.length&&!arret){
          const item=file[0],r=trouver(item);
          if(!r)throw Error('Réservation expirée. Retire le lot et réserve-le à nouveau.');
          await renouveler(r);
          if(arret)break;
          timer=setInterval(()=>renouveler(r).catch(()=>{arret=true;etat.textContent='Connexion perdue. File suspendue.';}),60000);
          const prefix=(total-file.length+1)+' / '+total+' · '+r.id+' · ';
          if(!item.job){
            const {dossier,archive,juge_local,gpu,batch}=item;
            const retour=await requete(racine+'/local/demarrer',json({dossier,archive,juge_local,gpu,batch}));
            item.job=retour.id;sauver('queue',file);
          }
          await suivreJob(item.job,j=>{
            etat.textContent=prefix+(j.progression||j.etat);
            if(['Erreur','Annulé'].includes(j.etat)){delete item.job;sauver('queue',file);}
          });
          await renouveler(r);
          const retour=await requete(racine+'/local/contribution',json({dossier:item.dossier,job:item.job,
            cle:r.cle,pseudo:r.pseudo,materiel:item.materiel,url:r.url,jeton:r.jeton}));
          clearInterval(timer);
          if(!retour.envoye)throw Error(retour.erreur||'Envoi impossible. Le résultat est conservé.');
          file.shift();dessinerFile();
          etat.textContent=prefix+'Contribution envoyée.';
          await actualiser();
        }
        etat.textContent=file.length?'File suspendue.':'Toutes les contributions ont été envoyées.';
      }catch(e){etat.textContent='File suspendue. '+e.message;}
      finally{clearInterval(timer);volontaire=enCalcul=false;dessinerFile();}
    });
  }
  function initCatalogue() {
    action('co-actualiser',actualiser);
    action('co-creer',()=>{
      $('co-titre').textContent='Créer un projet';
      $('collab-coord').hidden=false;
      $('collab-form-creer').hidden=false;
      $('collab-projet').hidden=true;
      $('collab-nom').focus();
    });
    action('co-inviter',()=>{$('co-invitation').hidden=false;$('collab-serveur').focus();});
    action('co-fermer-invitation',()=>{$('co-invitation').hidden=true;});
    action('co-fermer',()=>{$('collab-coord').hidden=true;});
    action('co-gerer',()=>gestion(catalogue.find(v=>cleProjet(v)===selection).identite.projet_id));
    action('co-lier',async()=>{
      if(!$('co-chemin').value.trim())throw Error('Choisis la base INT4 à associer.');
      await gestion(projetCourant,$('co-chemin').value.trim());await actualiser();
    });
    $('co-filtres').onclick=e=>{if(e.target.dataset.filtre)filtrer(e.target.dataset.filtre);};
    $('co-catalogue').onclick=e=>{
      if(e.target.hasAttribute('data-debut'))$('co-creer').click();
      const b=e.target.closest('[data-projet]');if(b){
        if(selection!==b.dataset.projet) $('collab-coord').hidden=true;
        selection=b.dataset.projet;dessiner();
      }
    };
    $('co-offres').onclick=e=>{if(e.target.dataset.reserver)reserver(e.target.dataset.reserver).catch(erreur);};
    $('co-mes-lots').onclick=async e=>{
      const b=e.target;
      const r=engagements[b.dataset.kit??b.dataset.liberer];
      if(!r)return;
      try{
        if(enCalcul)throw Error('Attends la fin du calcul en cours.');
        if(file.some(i=>i.cle===r.cle))throw Error('Retire ce lot de la file avant de le modifier.');
        b.disabled=true;
        const url=r.url+racine+'/taches/'+r.id;
        if(b.dataset.liberer!=null){
          await requete(url+'/liberer',json({},entete(r)));
          if(courant===r){clearInterval(battement);battement=null;courant=null;lotImporte=null;$('collab-execution').hidden=$('collab-lot-info').hidden=true;}
          info('Lot libéré. Un autre participant peut le réserver.');
        }else{
          info('Préparation du kit…');
          const rep=await fetch(url+'/kit',{headers:entete(r),redirect:'error'});
          if(!rep.ok)throw Error((await rep.json()).detail||'Kit indisponible.');
          await importerKit(await rep.blob(),r);
          info('Kit chargé. Vérifie les réglages avant de démarrer.');
          $('collab-execution').scrollIntoView({block:'nearest'});
        }
        await actualiser();
      }catch(e){erreur(e);}finally{b.disabled=false;}
    };
    for(const id of ['co-lignes','co-nombre','collab-fabrique-plages'])$(id).oninput=majApercu;
    majApercu();
    const ouvrir=()=>{
      if(location.hash!=='#collab')return;
      actualiser().catch(erreur);
      requete('/api/stockage').then(volumes=>{
        const bases=$('co-bases');bases.replaceChildren();
        for(const v of Object.values(volumes))for(const [nom,x] of Object.entries(v.reprises||{})){
          if(!x.branche&&!x.fusion&&!x.progression&&!x.sft)bases.append(new Option((x.config.precision_experts||'int4').toUpperCase()+' · '+nom+' · '+x.config.etages+tr(' étages',' stages'),v.chemin+'/'+nom));
        }
      }).catch(erreur);
    };
    async function suiviRelay(){
      if(location.hash!=='#run')return;
      const zone=$('relay-run');
      const projets=(await requete(racine+'/projets')).filter(p=>p.identite.relay);
      await Promise.all(projets.map(async p=>{
        const i=p.identite,r=i.relay;
        if(r.fini||p.taches.some(x=>!['terminee','integree'].includes(x.statut)))return;
        const e=await requete(racine+'/projets/'+i.projet_id+'/relay',json({action:'etat'}));
        if(e.job){
          const job=await requete('/api/jobs/'+e.job);
          r.mesures=job.mesures;
          r.libelle=job.erreur?tr('Échec de consolidation','Alignment failed'):tr('Consolidation','Alignment');
        }
      }));
      zone.hidden=!projets.length;
      zone.innerHTML=projets.map(p=>{
        const i=p.identite,r=i.relay,n=p.taches.filter(x=>['integree','terminee'].includes(x.statut)).length;
        return '<h3>Synchro Relay · '+esc(i.nom)+' · '+esc(i.precision.toUpperCase())+'</h3><p>'+
          tr('Tour ','Round ')+r.tour+' · '+n+'/'+p.taches.length+tr(' étages reçus',' stages received')+' · '+
          esc(r.libelle||(r.fini?tr('Consolidé','Aligned'):r.fusion?tr('Assemblé','Merged'):tr('Collecte','Collecting')))+
          '</p><progress value="'+n+'" max="'+p.taches.length+'"></progress><p>'+
          p.taches.map(x=>'E'+x.params.etage+' · '+esc(x.params.machine)+' · '+esc(tr(statuts[x.statut],({reservee:'Claimed',disponible:'Available',terminee:'Received',integree:'Merged'})[x.statut]))).join(' &nbsp; / &nbsp; ')+
          '</p>'+esc(mesureRelay(r.mesures))+' <a href="#collab">'+tr('Gérer la rotation','Manage rotation')+'</a>';
      }).join('');
    }
    const suivi=()=>suiviRelay().catch(()=>{$('relay-run').hidden=true;});
    addEventListener('hashchange',suivi);suivi();setInterval(suivi,15000);
    addEventListener('hashchange',ouvrir);ouvrir();
    setInterval(()=>{if(location.hash==='#collab')actualiser().catch(erreur);},15000);
  }

  function initCoordinateur() {
    $('collab-type-lot').addEventListener('change', () => afficherChampsLot());
    afficherChampsLot();
    $('collab-form-creer').addEventListener('submit', async (e) => {
      e.preventDefault();
      try {
        const projet = await requete('/api/collab/projets', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ nom: $('collab-nom').value.trim(),
            description: $('collab-description').value.trim(), base: $('collab-base').value.trim() }),
        });
        await gestion(projet.projet_id);
        $('collab-form-creer').reset();
        filtrer('tous');
        await actualiser();
        info('Projet créé. Publie maintenant les lots que les autres pourront réserver.');
      } catch (e) { erreur(e); }
    });

    $('collab-copier').addEventListener('click', async () => {
      const texte = `${$('collab-url').textContent}  jeton : ${$('collab-jeton').textContent}`;
      try {
        await navigator.clipboard.writeText(texte);
        afficherEtat('collab-etat', 'URL et jeton copiés.');
      } catch {
        afficherEtat('collab-etat', 'Copie impossible : sélectionne le texte manuellement.', true);
      }
    });

    $('collab-form-lot').addEventListener('submit', async (e) => {
      e.preventDefault();
      if (!projetCourant) return;
      const type = $('collab-type-lot').value;
      let params;
      if (type === 'etage_int4') {
        params = { etage: +$('collab-etage').value, pas: +$('collab-pas').value,
          batch: +$('collab-batch-lot').value, seed: +$('collab-seed').value,
          corpus_archive: $('collab-archive-source').value.trim() || null,
          corpus_sha256: $('collab-corpus-sha').value.trim() || null };
      } else if (type === 'fabrique_corpus') {
        try {
          params = { projet: $('collab-fabrique-projet').value.trim(),
            recette: $('collab-fabrique-recette').value.trim(),
            plages: $('collab-fabrique-plages').value.trim() ? JSON.parse($('collab-fabrique-plages').value) :
              {[$('co-source').value]:[+$('co-debut').value,+$('co-debut').value + +$('co-lignes').value]},
            seuil: +$('collab-fabrique-seuil').value };
        } catch {
          afficherEtat('collab-etat', 'Les plages doivent être un objet JSON valide.', true);
          return;
        }
      } else {
        params = { etape_ou_branche: $('collab-etape-branche').value.trim(),
          graines: $('collab-graines').value.split(',').map((g) => parseInt(g, 10)).filter((g) => !Number.isNaN(g)),
          profil_audit: $('collab-profil-audit').value,
          checkpoint: $('collab-checkpoint').value.trim() || null };
      }
      try {
        const res = await requete(`/api/collab/projets/${projetCourant}/taches`, {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ type, params, preparer:type==='fabrique_corpus',
            nombre:$('collab-fabrique-plages').value.trim()?1:+$('co-nombre').value }),
        });
        afficherEtat('collab-etat', res.ids.length===1?'Lot publié.':res.ids.length+' lots publiés.');
        filtrer('tous');
        selection=location.origin+'#'+projetCourant;
        await actualiser();
      } catch (e) {
        afficherEtat('collab-etat', e.message, true);
      }
    });

    $('collab-integrer').addEventListener('click', async () => {
      if (!projetCourant) return;
      try {
        const resultat = await requete(`/api/collab/projets/${projetCourant}/integrer`, {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ lancer_couture: $('collab-couture').checked }),
        });
        const resume = `Fabrique : ${resultat.fabrique.length} · INT4 : ${resultat.int4.length} · `
          + `Évaluations : ${resultat.evaluation.length}`;
        afficherEtat('collab-etat', `${resume}. ${resultat.fusion ? 'Fusion : ' + resultat.fusion : ''}`
          + (resultat.bilan ? ' Bilan : ' + resultat.bilan : '')
          + (resultat.commande_couture ? ' Couture : ' + resultat.commande_couture.join(' ') : ''));
        await actualiser();
      } catch (e) {
        afficherEtat('collab-etat', e.message, true);
      }
    });
  }

  function afficherChampsLot() {
    const type = $('collab-type-lot').value;
    $('collab-champs-etage').hidden = type !== 'etage_int4';
    $('collab-champs-fabrique').hidden = type !== 'fabrique_corpus';
    $('collab-champs-eval').hidden = type !== 'evaluation';
  }

  // -- Contributeur ------------------------------------------------------------------

  let jobLot = null;
  async function importerKit(corps, distant = false) {
    if(enCalcul)throw Error('Attends la fin du calcul en cours.');
    const retour = await fetch('/api/collab/local/importer', { method: 'POST', body: corps });
    const donnees = await retour.json().catch(() => null);
    if (!retour.ok) throw new Error((donnees && donnees.detail) || `Erreur ${retour.status}`);
    if(enCalcul)throw Error('Attends la fin du calcul en cours.');
    if(distant && (donnees.lot.tache_id!==distant.id || donnees.lot.projet_id!==distant.projet.split('#').at(-1)
        || (distant.type&&donnees.lot.type!==distant.type)
        || (distant.type==='etage_int4'&&distant.base!==donnees.lot.empreinte_base)))
      throw Error('Le kit ne correspond pas à la réservation.');
    courant = distant || null;
    dessinerFile();
    if(courant){
      serveurContributeur=courant.url;
      jetonContributeur=courant.jeton;
      $('collab-pseudo').value=courant.pseudo;
    }
    if (!distant) {
      serveurContributeur = '';
      jetonContributeur = '';
    }
    lotImporte = donnees;
    $('collab-lot-info').hidden = false;
    jobLot = null;
    clearInterval(battement);
    battement = null;
    const {lot} = donnees;
    const int4 = lot.type === 'etage_int4';
    $('collab-batch-local').disabled=!!lot.params.tour;
    $('collab-batch-local').value=lot.params.batch||'';
    const collecte = lot.type === 'fabrique_corpus';
    $('collab-lot-info').textContent = 'Lot ' + lot.tache_id + ' · ' + lot.type + ' · ' + lot.projet_id;
    const details = document.createElement('pre');
    details.className = 'log';
    details.textContent = JSON.stringify(lot.params, null, 2);
    if(lot.params.tour){
      $('collab-lot-info').textContent='Synchro Relay · '+detail(lot)+tr(' · Seul cet étage apprend. Lance le calcul puis envoie le résultat au coordinateur.',' · Only this stage learns. Run the job and send the result to the coordinator.');
    }else $('collab-lot-info').append(details);
    $('collab-execution').hidden = false;
    $('collab-envoyer').disabled = true;
    $('collab-demarrer').disabled = false;
    $('collab-archive-champ').hidden = !int4 || !!lot.params.corpus_inclus;
    $('collab-archive-locale').value = '';
    $('collab-juge-champ').hidden = !collecte;
    $('collab-juge').checked = false;
    $('collab-batch-local').closest('label').hidden = !int4;
    $('collab-gpu').closest('label').hidden = lot.type === 'evaluation';
    afficherEtat('collab-execution-etat', int4 ? 'Le corpus sera vérifié avant le premier pas.'
      : collecte ? 'Les lignes réservées seront annotées dans ce kit. Le coordinateur réunira les partitions.'
      : 'L’audit utilise le CPU et les graines du lot. Le rapport sera joint à ta contribution.');
  }

  function initContributeur() {
    $('collab-form-rejoindre').addEventListener('submit', async (e) => {
      e.preventDefault();
      try {
        const entree=$('collab-serveur').value.trim();
        const url=new URL(entree.includes('://')?entree:'http://'+entree);
        if(url.username||url.password||url.search||url.hash||url.pathname!=='/'||
           !(url.protocol==='https:'||(url.protocol==='http:'&&['127.0.0.1','localhost','[::1]'].includes(url.hostname))))
          throw Error('Utilise un tunnel local ou une adresse HTTPS.');
        const inv={url:url.origin,jeton:$('collab-jeton-saisi').value.trim()};
        const [vue]=await requete(inv.url+racine+'/projets',{headers:entete(inv)});
        if(!vue)throw Error('Aucun projet associé à cette invitation.');
        selection=cleProjet({...vue,...inv});
        invitations=invitations.filter(i=>i.projet!==selection);
        if(inv.url!==location.origin)invitations.push({...inv,projet:selection});
        sauver('invitations',invitations);
        filtrer('tous');
        await actualiser();
        selection=cleProjet({...vue,...inv});dessiner();
        $('co-invitation').hidden=true;
        $('collab-form-rejoindre').reset();
        info('Invitation ouverte. Choisis un lot disponible.');
      } catch(e) { erreur(e); }
    });

    const zone = $('collab-zone-kit');
    zone.addEventListener('click', () => $('collab-fichier-kit').click());
    zone.addEventListener('dragover', (e) => { e.preventDefault(); zone.classList.add('survol'); });
    zone.addEventListener('dragleave', () => zone.classList.remove('survol'));
    zone.addEventListener('drop', async (e) => {
      e.preventDefault();
      zone.classList.remove('survol');
      const fichier = e.dataTransfer.files[0];
      if (fichier) await importerKit(fichier).catch(e => afficherEtat('collab-execution-etat', e.message, true));
    });
    $('collab-fichier-kit').addEventListener('change', async (e) => {
      const fichier = e.target.files[0];
      if (fichier) await importerKit(fichier).catch(e => afficherEtat('collab-execution-etat', e.message, true));
    });

    $('collab-demarrer').addEventListener('click', async () => {
      if (!lotImporte || enCalcul) return;
      const precedent = lotImporte;
      enCalcul=true;dessinerFile();
      $('collab-demarrer').disabled = true;
      $('collab-envoyer').disabled = true;
      try {
        if(courant)await renouveler(courant);
        const retour = await requete('/api/collab/local/demarrer', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ dossier: `${lotImporte.dossier}/lots/${lotImporte.lot.tache_id}`,
            archive: $('collab-archive-locale').value.trim(), juge_local: $('collab-juge').checked,
            gpu: $('collab-gpu').value, batch: +$('collab-batch-local').value || undefined }),
        });
        if (precedent !== lotImporte) return;
        demarrerBattement();
        await suivreJob(retour.id, (j) => {
          if (precedent === lotImporte) afficherEtat('collab-execution-etat', j.progression || j.etat);
        });
        if (precedent !== lotImporte) return;
        jobLot = retour.id;
        $('collab-envoyer').disabled = false;
        afficherEtat('collab-execution-etat', 'Calcul terminé. Tu peux envoyer cette contribution.');
      } catch (e) {
        clearInterval(battement);battement=null;
        if (precedent !== lotImporte) return;
        $('collab-demarrer').disabled = false;
        afficherEtat('collab-execution-etat', e.message, true);
      } finally {enCalcul=false;dessinerFile();}
    });

    $('collab-envoyer').addEventListener('click', async () => {
      if (!lotImporte||enCalcul) return;
      enCalcul=true;dessinerFile();
      try {
        const retour = await requete('/api/collab/local/contribution', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ dossier: `${lotImporte.dossier}/lots/${lotImporte.lot.tache_id}`,
            job: jobLot, cle:courant?.cle, pseudo: courant?.pseudo || $('collab-pseudo').value.trim(), materiel: $('collab-materiel').value.trim(),
            url: serveurContributeur,
            jeton: jetonContributeur }),
        });
        afficherEtat('collab-execution-etat', retour.envoye
          ? `Contribution envoyée au serveur (statut ${retour.envoye}).`
          : `Archive prête : ${retour.archive}. Télécharge-la : ${retour.archive.split('/').pop()}`);
        if (retour.envoye) {
          clearInterval(battement);
          battement = null;
          $('collab-envoyer').disabled = true;
          await actualiser();
        }
        if (retour.erreur) afficherEtat('collab-execution-etat', 'Envoi impossible · ' + retour.erreur + ' · Archive disponible sur ta machine.', true);
        if (!retour.envoye) window.open(`/api/collab/local/telecharger/${retour.archive.split('/').pop()}`);
      } catch (e) {
        afficherEtat('collab-execution-etat', e.message, true);
      } finally {enCalcul=false;dessinerFile();}
    });
  }

  function demarrerBattement() {
    if (battement || !serveurContributeur || !jetonContributeur) return;
    battement = setInterval(async () => {
      if (!lotImporte) return;
      try {
        await requete(`${serveurContributeur}/api/collab/taches/${lotImporte.lot.tache_id}/battement`, {
          method: 'POST',
          headers: {...entete(courant),'Content-Type':'application/json'},
          body: JSON.stringify({pseudo:courant.pseudo}),
        });
      } catch { /* le bail se renouvellera au battement suivant */ }
    }, 60000);
  }

  function init() {
    $('collab-pseudo').addEventListener('input',dessiner);
    new MutationObserver(()=>{if(location.hash==='#collab')actualiser().catch(erreur);})
      .observe(document.documentElement,{attributes:true,attributeFilter:['lang']});
    initCoordinateur();
    initContributeur();
    initFile();
    initCatalogue();
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();