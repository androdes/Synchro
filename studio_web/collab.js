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
      $('co-description').textContent=p.identite.description||'Choisis le travail qui te convient.';
      $('co-offres').innerHTML=p.taches.filter(t=>filtre==='tous'||t.type===filtre).map(t=>
        '<div class="co-ligne"><div><small>'+types[t.type]+' · '+esc(t.id)+'</small><strong>'+esc(detail(t))+'</strong></div>'+
        (t.statut==='disponible'?'<button class="primary" data-reserver="'+esc(t.id)+'">Réserver</button>':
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
  function afficherTableau(p) {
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
    $('co-modele').textContent=etages?'Base INT4 · '+etages+' étages · '+$('collab-etage').options.length+' à proposer.':'';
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
          if(!x.branche&&!x.fusion&&!x.progression)bases.append(new Option(nom+' · '+x.config.etages+' étages',v.chemin+'/'+nom));
        }
      }).catch(erreur);
    };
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
    const collecte = lot.type === 'fabrique_corpus';
    $('collab-lot-info').textContent = 'Lot ' + lot.tache_id + ' · ' + lot.type + ' · ' + lot.projet_id;
    const details = document.createElement('pre');
    details.className = 'log';
    details.textContent = JSON.stringify(lot.params, null, 2);
    $('collab-lot-info').append(details);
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
    initCoordinateur();
    initContributeur();
    initFile();
    initCatalogue();
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();