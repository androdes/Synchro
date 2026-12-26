'use strict';
// Lecture seule. Les conseils prennent les estimations déjà calculées par le simulateur.
function conseilAtelier(page,id,c,x,en){
  const t=(fr,anglais)=>en?anglais:fr;
  const n=v=>Number(v).toLocaleString(en?'en-US':'fr-FR',{maximumFractionDigits:2});
  const gio=v=>n(v/2**30)+t(' Gio',' GiB');
  const {mode,objectifs:obj,gpu,memoire:m,ram,disque,besoinDisque,corpusSft,sft}=x;
  const pagine=c.stockage!=='standard',ajout=mode==='ajouter_etage',reprise=mode==='resume';
  const base=reprise||ajout,actif=c.construction_int4?.actif??c.etage_actif;
  const libre=gpu?.libre, connu=Number.isFinite(libre)&&Number.isFinite(m.vram);
  const serre=connu&&m.vram>libre*.85, depasse=connu&&m.vram>libre*(pagine ? .9 : 1);
  const ramPrevue=m.residentCpu+m.relaisRam+(c.device==='cpu'?m.vram:0);
  const peuRam=Number.isFinite(ram)&&ramPrevue>ram*.8;
  const plein=Number.isFinite(disque)&&besoinDisque>disque;
  const cpu=c.device==='cpu',tech=obj.has('python')||obj.has('raisonnement'),chat=obj.has('dialogue');
  const varie=tech||chat||obj.size>1;
  const noms={texte:t('français','French'),dialogue:t('dialogue','chat'),python:t('code','code'),raisonnement:t('raisonnement','reasoning')};
  const exercices={texte:t('continuer une histoire sans perdre les personnages','continue a story without losing track of characters'),dialogue:t('répondre à une relance qui reprend un détail','answer a follow-up that refers to an earlier detail'),python:t('passer des tests sur des entrées inédites','pass tests on unseen inputs'),raisonnement:t('résoudre le même problème avec des nombres différents','solve the same problem with different numbers')};
  const objectifs=[...obj].map(k=>noms[k]).join(' + ');
  const test=[...obj].map(k=>exercices[k]).join(t(' et ',' and '));
  const repriseLecture=x.recette&&base;
  const budget=connu?t('Pic GPU estimé ','Estimated GPU peak ')+gio(m.vram)+t(' pour ',' against ')+gio(libre)+t(' libres.',' free.'):
    cpu?t('Calcul sur CPU.','CPU computation.'):t('VRAM libre inconnue, vérifie le pic au premier essai.','Free VRAM unknown. Check peak use on the first trial.');
  const avisLot=depasse||serre?c.batch>1?t('Essaie un batch de ','Try a batch of ')+Math.floor(c.batch/2)+t(' puis vérifie la jauge. La marge mémoire est faible.',' and check the gauge. Memory headroom is low.'):
    t('Le batch vaut déjà 1. Réduis le cache ou active le recalcul si disponible, car la marge est faible.','Batch size is already 1. Reduce cache or enable recomputation if available because headroom is low.'):
    !connu?t('Commence par un petit essai. Sans mesure GPU, un batch supérieur reste incertain.','Start with a short trial. Without GPU measurements, a larger batch is uncertain.'):
    sft?t('Garde ce batch pour le premier passage. À corpus fixe, l’augmenter réduit le nombre de corrections.','Keep this batch for the first pass. Raising it reduces the number of updates on a fixed corpus.'):
    t('Mesure le débit au batch actuel de ','Measure throughput at the current batch size of ')+c.batch+t(' avant de l’augmenter. La mémoire libre ne prédit pas la vitesse.',' before raising it. Free memory does not predict speed.');
  const garde=t('Conserve la recette de la sauvegarde pour comparer les progrès sur les mêmes données. Un changement peut modifier le parcours de lecture.','Keep the checkpoint recipe to compare progress on the same data. Changes can alter the reading sequence.');
  const cible=t('Teste sur des exemples inédits pour vérifier si le modèle sait ','Use unseen examples to check whether the model can ')+test+'.';
  const prudent=t('Fais d’abord une courte mesure sur cette machine. Une estimation de mémoire ne garantit ni le débit ni la stabilité.','Run a short trial on this machine first. A memory estimate guarantees neither speed nor stability.');
  const txt={
    objectifs:cible,
    strategie:ajout?t('Garde l’ajout si la base est déjà utile. Compare le nouvel étage à la base seule pour voir ce que le calcul supplémentaire apporte.','Keep the extension if the base is already useful. Compare the new stage with the original to justify the extra work.'):
      reprise?t('Reprends pour poursuivre le même apprentissage. Pour changer de tâche, une adaptation repart avec un optimiseur neuf.','Resume to continue the same task. Fine-tuning starts a fresh optimizer for a different task.'):
      chat?t('Si ta base complète déjà des phrases cohérentes, adapte-la sur des dialogues. Sinon commence par le texte suivi, car le SFT seul enseigne mal les bases de la langue.','If the base already completes coherent sentences, fine-tune on dialogues. Otherwise start with continuous text because SFT alone is poor at teaching language fundamentals.'):
      t('Évalue une base existante avant de repartir de zéro. Tu éviteras de réapprendre ce qu’elle maîtrise déjà.','Evaluate an existing base before starting over. This avoids relearning skills it already has.'),
    base:mode==='nouveau'?serre?avisLot:t('Pars du profil le plus simple qui couvre ton objectif. Un modèle plus gros laisse moins de mémoire au contexte et au batch.','Use the simplest preset that covers your goal. A larger model leaves less memory for context and batches.'):
      t('Choisis la sauvegarde qui réussit le mieux ce test, même si elle est plus ancienne. ','Choose the checkpoint that performs best on this test, even if it is older. ')+cible,
    machine:cpu||!gpu?prudent:t('Utilise la carte qui a le plus de mémoire totale pour le calcul principal. ','Use the card with the most total memory for the main computation. ')+(x.aux?t('Réserve les évaluations compatibles à ','Offload supported evaluations to ')+x.aux+t(' pour limiter la concurrence avec l’entraînement.',' to reduce contention with training.'):t('Décale les tests lourds pour éviter de partager la VRAM.','Stagger heavy tests to avoid sharing VRAM.')),
    architecture:serre?avisLot:ajout?t('Reprends les dimensions du dernier étage pour le premier essai. À largeur et Top-K constants, tu isoleras mieux l’effet du nouvel étage.','Start with the last stage’s dimensions. Keeping width and Top-K fixed makes the effect of the new stage easier to isolate.'):
      base||sft?t('Conserve les dimensions du checkpoint pour réutiliser ses poids sans incompatibilité.','Keep checkpoint dimensions so its weights remain compatible.'):
      tech?t('Préserve assez de contexte pour un problème et sa solution avant d’élargir les couches. Une solution tronquée prive le modèle de la conclusion.','Leave room for a problem and its solution before widening layers. Truncation removes the conclusion.'):
      t('Commence avec des étages uniformes. Leur coût et leurs progrès seront plus faciles à comparer.','Start with uniform stages so their costs and progress are easier to compare.'),
    memoire:page===3?(serre?avisLot:t('Mesure d’abord sans déchargement supplémentaire. Les transferts CPU peuvent ralentir chaque pas.','Measure without extra offloading first. CPU transfers can slow each step.')):
      plein?t('Libère de la place avant de lancer. Il manque environ ','Free storage before starting. The estimated shortfall is ')+gio(besoinDisque-disque)+'.':
      pagine?peuRam?t('Simule le stockage sur disque. La RAM estimée dépasse 80 % de la mémoire libre, ce qui laisse peu de marge.','Simulate disk storage. Estimated RAM exceeds 80% of free memory, leaving little headroom.'):
      c.stockage==='ram'&&Number.isFinite(ram)?t('Garde les experts en RAM pour limiter les lectures disque. Besoin estimé de ','Keep experts in RAM to reduce disk reads. Estimated need is ')+gio(ramPrevue)+t(' sur ',' out of ')+gio(ram)+'.':prudent:
      serre?avisLot:t('Garde le stockage standard pour le premier essai afin d’éviter les transferts de pages.','Keep standard storage for the first trial to avoid paging overhead.'),
    transferts:serre?t('Réduis d’abord le cache GPU. Il occupe de la VRAM même si le nombre d’experts choisis reste identique.','Reduce the GPU cache first. It occupies VRAM even when routing stays the same.'):
      t('Essaie le préchargement si la mémoire le permet. Il peut masquer le temps de transfert pendant le calcul. Compare les tokens par seconde.','Try prefetching if memory permits. It can overlap transfers and computation. Compare tokens per second.'),
    sauvegarde:c.stockage==='ram'?t('Commence par 5 minutes pour limiter le travail perdu. Si les copies ralentissent le calcul, espace-les après observation.','Start at five minutes to limit lost work. Space copies out if they slow computation.'):
      t('Commence avec des paquets courts pour pouvoir arrêter rapidement. Agrandis-les seulement si les écritures freinent le débit.','Start with short groups for faster stops. Increase them only if writes limit throughput.'),
    joint:!connu||m.paire>libre*.85||serre?t('Préfère le gel strict. La marge pour deux étages ensemble est faible ou inconnue.','Prefer strict freezing. Headroom for two stages is low or unknown.'):
      t('Teste la consolidation automatique si tu acceptes de modifier le voisin. Elle limite la durée du travail conjoint pour faciliter l’adaptation.','Try automatic consolidation if the previous stage may change. It limits joint work while helping the stages adapt.'),
    film:pagine?t('Observe les allers-retours des experts. Ils expliquent pourquoi la carte peut attendre même si elle a assez de mémoire.','Watch expert transfers. They explain GPU stalls even when memory is sufficient.'):
      t('Compare entraînement et génération pour repérer les calculs qui disparaissent quand les poids restent fixes.','Compare training and generation to see which work disappears when weights stay fixed.'),
    bilan:serre?avisLot:ajout?t('Vérifie que seul le nouvel étage apprend au départ. Tu pourras ainsi attribuer la différence à cet ajout.','Check that only the new stage trains initially. This helps attribute differences to the addition.'):cible,
    confirme:t('Utilise ce corpus seul pour garder une comparaison reproductible. Vérifie que la validation contient des exemples distincts.','Use this corpus alone for reproducibility. Check that validation has separate examples.'),
    recits:t('Garde une majorité de récits naturels pour varier les styles et des scènes contrôlées pour tester le suivi des personnages.','Keep mostly natural stories for variety and some controlled scenes to test character tracking.'),
    source:repriseLecture?garde:sft?t('Choisis des échanges complets en local pour que le Studio puisse mesurer les réponses supervisées avant le lancement.','Use complete local conversations so Studio can measure supervised answers before training.'):
      tech?t('Associe les exemples à leurs solutions vérifiées. Les énoncés seuls ne montrent pas comment résoudre la tâche.','Pair examples with verified solutions. Questions alone do not demonstrate how to solve them.'):
      t('Privilégie des documents suivis et variés. Le modèle a besoin de lire ce qui relie les phrases.','Prefer varied continuous documents. The model needs to see links between sentences.'),
    dialogues:chat?t('Inclue des relances qui changent un détail. Une réponse passe-partout ne suffira plus à réussir.','Include follow-ups that change a detail so generic replies cannot succeed.'):cible,
    depot:t('Vérifie un extrait et la licence avant de retenir le dépôt. Le titre seul ne décrit ni la qualité ni les droits d’usage.','Check a sample and the license. A title alone does not establish quality or permitted use.'),
    recette:base?garde:cible,
    lecture:repriseLecture?garde:t('Active la lecture personnalisée pour contrôler le remplissage et éviter de relire trop de copies. Tu peux conserver les fichiers d’origine.','Enable custom reading to control packing and limit repeated copies without changing the original files.'),
    fenetres:serre?t('Compare les deux modes sur quelques pas. Une fenêtre pleine augmente le travail utile mais peut relever le pic mémoire.','Compare both modes over a few steps. A full window increases useful work but may raise peak memory.'):
      t('Active le regroupement pour éviter les places vides, surtout avec des textes courts. Contrôle le débit utile.','Enable packing to avoid empty positions, especially with short texts. Check useful throughput.'),
    unite:c.hf_dataset?t('Choisis les tokens pour que les documents longs ne déséquilibrent pas les proportions visées.','Use tokens so long documents do not skew the target balance.'):t('Garde les tokens. Avec une source locale unique, changer d’unité ne crée pas de nouveau mélange.','Keep tokens. A single local source has no other sources to rebalance against.'),
    langue:varie?t('Garde toutes les langues pour préserver aussi les exemples courts et techniques que le détecteur peut mal classer.','Keep all languages to preserve short or technical examples the detector may misclassify.'):
      t('Sur une source multilingue brute, essaie Français et contrôle les extraits. Sur un corpus déjà trié, évite un second filtre.','Try French on raw multilingual data and check samples. Avoid filtering an already curated corpus twice.'),
    relecture:c.hf_dataset?t('Pour préserver les proportions, recycle les sources et surveille les petits jeux qui se répètent.','Recycle sources to preserve shares and monitor small datasets for repetition.'):t('Avec un seul dossier, garde le réglage actuel. Il n’y a pas d’autre source à attendre.','Keep the current setting for one folder. There is no other source to wait for.'),
    doublons:t('Active le dédoublonnage sur du texte brut. Chaque copie évitée laisse davantage de place à un autre exemple.','Enable deduplication for raw text so repeated copies leave room for other examples.'),
    variantes:tech||cpu?t('Désactive ce filtre pour le premier essai. Il coûte du CPU et une petite différence peut changer la solution.','Leave this filter off initially. It costs CPU time and small differences can change the answer.'):t('Active-le si les extraits révèlent des copies légèrement modifiées. Sinon économise le travail CPU.','Enable it if samples reveal near copies. Otherwise save CPU work.'),
    score:varie?t('Préfère le tri adapté au domaine. Un score littéraire peut pénaliser une formule ou un dialogue.','Use domain-aware scoring. A literary score can penalize formulas or dialogue.'):t('Essaie le score Récits pour travailler la continuité narrative. Pour du français général, garde un tri plus large.','Try story scoring for narrative continuity. Keep broader scoring for general French.'),
    seuil:t('Commence avec un seuil modéré, par exemple 40, puis examine les rejets. La bonne valeur dépend de la distribution des notes.','Start with a moderate threshold such as 40 and inspect rejections. The right value depends on score distribution.'),
    filtre:varie?t('Laisse ce filtre désactivé pour protéger les dialogues brefs, les formules et le code.','Leave this off to preserve short dialogue, formulas and code.'):t('Réserve ce filtre au web brut. Sur des livres déjà nettoyés, il risque surtout de retirer de courts passages.','Reserve this for raw web text. On cleaned books it may mainly remove short passages.'),
    composition:base?garde:obj.size>1?t('Ajuste les parts par compétence pour éviter que la plus grosse source monopolise les exemples.','Set skill shares so the largest source does not dominate.'):t('Commence avec un mélange commun pour isoler l’effet du modèle.','Start with a shared blend to isolate the effect of the model.'),
    etages:ajout?garde:t('Garde une recette commune tant que tu compares les étages. Des textes différents brouillent la comparaison.','Keep one blend when comparing stages. Different texts confound the comparison.'),
    domaines:cible,
    extraits:t('Lis les premiers extraits avant de lancer le calcul. Vérifie qu’ils contiennent réellement les exemples visés.','Read samples before starting computation. Check that they contain the intended examples.'),
    verification:base?garde:t('Garde la même graine pour le prochain essai afin de limiter les variations dues au tirage.','Keep the same seed for the next trial to reduce variation from sampling.'),
    lot:avisLot,
    pas:sft?t('Commence par un passage pour limiter la mémorisation. ','Begin with one pass to limit memorization. ')+(corpusSft?.fenetres&&c.batch?t('Avec ce batch, prévois environ ','At this batch size, plan for about ')+n(Math.ceil(corpusSft.fenetres/c.batch))+t(' pas.',' steps.'):t('Analyse les fenêtres avant de fixer les pas.','Measure windows before setting steps.')):
      t('Prévois un premier contrôle avant la fin des ','Plan an initial check before completing ')+n(c.pas)+t(' pas. La progression sur les textes inédits guidera la suite.',' steps. Progress on unseen texts should guide further training.'),
    lr:sft?t('Pars du taux automatique SFT. Des corrections trop grandes risquent d’effacer les acquis de la base.','Start with the automatic SFT rate. Large updates can erase prior skills.'):t('Garde le taux automatique comme référence avant de tester un autre batch. Tu pourras isoler les effets en comparant la perte.','Use the automatic rate as a baseline before testing another batch. Compare loss to separate the effects.'),
    validation:sft?t('Garde plusieurs validations par passage. Une perte qui remonte peut signaler que le modèle mémorise les réponses.','Keep several checks per pass. Rising loss can indicate memorized answers.'):t('Vise au moins trois contrôles pour voir une tendance. Un intervalle maximal indicatif est de ','Aim for at least three checks to see a trend. A suggested maximum interval is ')+n(Math.max(1,Math.floor(c.pas/3)))+t(' pas.',' steps.'),
    correction:actif>=0||ajout?t('Garde la correction locale pendant cette phase ciblée. Attends la sauvegarde pour essayer une passe globale.','Keep local updates in this targeted phase. Wait for a checkpoint before trying global training.'):t('Commence en automatique pour tenir compte du placement et des contraintes de mémoire.','Start in automatic mode to account for placement and memory constraints.'),
    ciblage:t('Mesure d’abord sans professeur ni gel supplémentaire. Tu sauras si le ciblage réduit le coût à qualité comparable.','Measure without a teacher or extra freezing first to assess savings at similar quality.'),
    contexte:t('Conserve la configuration initiale pour éviter de changer le chemin des informations en cours d’expérience.','Keep the initial setting to avoid changing information flow mid-experiment.'),
    sortie:c.etages<3?t('Garde la sortie complète. Le contrôleur demande au moins trois étages.','Keep full depth. The controller needs at least three stages.'):t('Évalue d’abord tous les étages. Compare ensuite la sortie anticipée sur les mêmes questions pour mesurer le compromis.','Evaluate full depth first. Compare early exit on the same prompts to measure the tradeoff.'),
    jury:t('Commence par la sortie finale seule. Compare ensuite l’arbitre sur les mêmes exemples pour vérifier sa valeur ajoutée.','Start with the final stage alone. Compare arbitration on identical examples to measure its benefit.'),
    vitesse:pagine?t('Conserve le moteur INT4 paginé. Les optimiseurs standard ne remplacent pas celui des experts paginés.','Keep the paged INT4 engine. Standard optimizers do not replace the paged expert optimizer.'):serre?avisLot:prudent,
    gpu:cpu?t('Conserve les opérations standard. Les kernels CUDA ne s’exécutent pas sur CPU.','Keep standard operations. CUDA kernels do not run on the CPU.'):prudent,
    cout:+c.cout_h>0?t('Vérifie la durée à partir du débit mesuré avant de retenir ce coût horaire.','Check duration against measured throughput before relying on this hourly estimate.'):t('Laisse zéro si tu ne paies pas de location. Le temps de calcul reste à prévoir.','Leave zero if you do not rent the machine. Still allow time for computation.'),
    final:plein?t('Libère du disque avant le lancement pour que les sauvegardes puissent aboutir.','Free disk space before starting so checkpoints can complete.'):serre?avisLot:cible
  };
  let aide=txt[id];
  // Une recette sauvegardée est plus informative qu’une préférence générique.
  if(repriseLecture&&page===2){
    const r=x.recette,oui=t('activé','on'),non=t('désactivé','off');
    const ancien={
      lecture:oui,fenetres:r.packing?oui:non,unite:r.unite==='documents'?t('documents','documents'):'tokens',
      langue:({toutes:t('toutes','all'),fr:t('français','French'),en:t('anglais','English'),es:t('espagnol','Spanish'),code:'code'})[r.langue],
      relecture:r.recycler===false?non:oui,doublons:r.dedup?oui:non,variantes:r.proches?oui:non,
      score:({non,domaine:t('adapté au domaine','domain-aware'),recit:t('récits','stories'),explication:t('explications','explanations')})[r.pedagogie||'non'],
      seuil:r.pedagogie&&r.pedagogie!=='non'?r.seuil:undefined,filtre:r.qualite?oui:non
    }[id];
    if(ancien!=null)aide=t('Reprends le réglage de la sauvegarde « ','Use the saved setting “')+ancien+
      (ajout?t(' ». En gardant la même lecture, tu isoleras mieux l’effet de E','”. Keeping the reading method fixed helps isolate the effect of E')+(c.etages-1)+'.':
      t(' ». Le modifier peut changer le flux et empêcher une reprise à l’identique.','”. Changing it may alter the stream and prevent an exact resume.'));
  }
  if(ajout&&x.croissance&&['strategie','base','bilan','final'].includes(id)&&!serre&&!plein){
    const {gains,patience,marge}=x.croissance;
    if(gains.length<patience)aide=t('Attends avant d’ajouter E','Wait before adding E')+(c.etages-1)+t('. Intervalles mesurés · ','. Measured intervals · ')+gains.length+'/'+patience+t('. Les données ne suffisent pas encore à confirmer un plateau.','. There is not enough evidence of a plateau yet.');
    else if(gains.at(-1)>marge)aide=t('Continue sur la base avant de l’agrandir. Sa perte a encore baissé de ','Continue training the base before expanding. Its loss still dropped by ')+n(gains.at(-1))+t(' % sur le dernier intervalle.','% over the latest interval.');
    else if(gains.at(-1)<-marge)aide=t('Vérifie les données et le taux avant cet ajout. La perte a augmenté de ','Check data and learning rate before expanding. Loss rose by ')+n(-gains.at(-1))+t(' % sur le dernier intervalle.','% over the latest interval.');
    else if(!gains.every(v=>Math.abs(v)<=marge))aide=t('Attends encore avant cet ajout. Les variations de perte ne sont pas stabilisées sur les derniers intervalles.','Wait before expanding. Loss changes have not stabilized over the latest intervals.');
  }
  if(id==='transferts'&&serre&&!c.cache_mio)aide=avisLot;
  if(cpu&&['machine','lot','transferts','film','vitesse'].includes(id))aide=peuRam?
    t('Réduis le batch avant de lancer. Le calcul et les données partagent la RAM.','Reduce batch size before starting. Computation and data share system RAM.'):
    t('Mesure quelques pas sur CPU avec un petit batch. Décale les tests lourds pour éviter de ralentir le calcul.','Measure a few CPU steps with a small batch. Schedule heavy checks separately to avoid contention.');
  if(!cpu&&id==='machine'&&x.cartes?.length===1)aide=t('Garde le GPU pour entraîner le modèle et le CPU pour les tests. Les tests utilisent ainsi la RAM sans réduire la VRAM du batch.','Keep training on the GPU and checks on CPU. Checks use system RAM without reducing VRAM for the batch.');
  if(id==='lot'&&reprise&&pagine&&actif<0&&!c.parcours_int4)aide=t('Garde le batch du checkpoint pour préserver la compatibilité de la reprise paginée.','Keep the checkpoint batch size to preserve paged resume compatibility.');
  if(id==='lr'&&pagine&&!sft)aide=c.couture?
    t('Pour la couture, le pic proposé de 0,00002 limite les changements sur les étages déjà entraînés.','For alignment, the proposed 0.00002 peak limits changes to trained stages.'):
    t('Le taux de base de 0,00006 sert de pic initial en BF16 et INT4. Le calendrier indique la correction réellement prévue à chaque pas.','The 0.00006 base rate is the initial peak for BF16 and INT4. The schedule shows the expected rate at each step.');
  if(id==='correction'&&c.etages===1)aide=t('Garde Automatique. Avec E0 seul, il n’y a pas encore d’autre étage à relier.','Keep Automatic. With E0 alone, there is no other stage to connect.');
  if(id==='jury'&&c.etages===1)aide=t('Laisse l’arbitre désactivé. E0 est seul à proposer une prédiction.','Leave arbitration off. Only E0 makes a prediction.');
  if(id==='validation'&&c.pas<3)aide=t('Valide à chaque pas pour cet essai très court. Il sera trop bref pour établir une tendance.','Validate every step during this very short trial. It is too short to establish a trend.');
  if(!aide)return '';
  const materiel=['machine','lot','architecture','memoire','transferts','joint','vitesse','gpu','bilan','final'].includes(id);
  const contexte=[objectifs,n(c.etages)+(c.etages===1?t(' étage',' stage'):t(' étages',' stages')),pagine?'INT4':c.experts?'MoE':t('dense','dense'),sft?'SFT':'',gpu?.nom||c.device].filter(Boolean).join(' · ');
  return '<aside class="avis-atelier"><b>'+t('Mon conseil','Recommendation')+'</b><p>'+esc(aide)+'</p>'+(materiel?'<p>'+esc(budget)+'</p>':'')+'<small>'+esc(contexte)+'</small></aside>';
}
