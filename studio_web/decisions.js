'use strict';
// Each entry compares concrete alternatives, followed by an analogy.
// Ordinary display text only. Configuration values never come from these labels.
const explicationsDecisions = {
  objectifs:[
    ['Compléter un texte|Apprendre sur des textes suivis|Tester la suite d’une histoire','Répondre à une demande|Montrer des conversations en SFT|Tester une relance inédite','Raisonner ou coder|Fournir des problèmes résolus|Vérifier le résultat sur un autre cas','Choisir une matière prépare le programme. Il faut encore fournir les exercices et passer un examen.'],
    ['Continue text|Learn from connected passages|Test a story continuation','Follow instructions|Show conversations during SFT|Test an unseen follow-up','Reason or code|Provide solved problems|Check the result on a new case','Choosing a subject sets the syllabus. The student still needs exercises and an exam.']],
  strategie:[
    ['Créer|Poids neufs|Tout apprendre','Reprendre|Poids et optimiseur conservés|Poursuivre le même travail','Ajouter|Un étage neuf au-dessus de la base|Apprendre à relire ses sorties','Adapter|Poids repris, optimiseur neuf|Apprendre une nouvelle tâche','Greffer|E0 et son vocabulaire conservés|Reconstruire les étages suivants','Tu peux ouvrir un cahier neuf, reprendre à la dernière page ou confier le brouillon à un nouveau relecteur.'],
    ['Create|Fresh weights|Learn from scratch','Resume|Keep weights and optimizer|Continue the same work','Add|One fresh stage above the base|Learn to refine its output','Fine-tune|Keep weights, reset optimizer|Learn a new task','Graft|Keep E0 and its vocabulary|Rebuild the remaining stages','Start a new notebook, pick up at the last page or give the draft to a new reviewer.']],
  profil:[
    ['Appliquer un profil|Charge ses réglages|Vérifier aussi les données et le budget','Garder les réglages|Conserve la configuration affichée|Ajuster les dimensions ensuite','Un profil est un patron de couture. Il donne les dimensions, mais le vêtement reste à fabriquer.'],
    ['Apply a preset|Loads its settings|Recheck data and budget too','Keep settings|Retains the displayed configuration|Adjust dimensions later','A preset is a sewing pattern. It gives you measurements, but the garment still needs to be made.']],
  base:[
    ['Même modèle, autre pas|Les poids peuvent différer|Comparer les résultats de validation','Autre modèle|Les couches et le vocabulaire peuvent changer|Vérifier le nom et le nombre d’étages','Deux cahiers de même épaisseur peuvent contenir des leçons différentes. Regarde aussi la dernière page remplie.'],
    ['Same model, different step|Weights may differ|Compare validation results','Different model|Layers and vocabulary may change|Check its name and stage count','Two equally thick notebooks can contain different lessons. Check the last completed page too.']],
  cpuSeul:[
    ['Entraînement|Les poids occupent la RAM|Réduis le batch si elle manque','Tests|Partagent le processeur|Décale les tests longs','Un seul bureau pour écrire et relire. Termine une tâche avant d’étaler la suivante.'],
    ['Training|Weights use system RAM|Reduce batch size if space is tight','Checks|Share the CPU|Schedule long checks separately','One desk for writing and reviewing. Finish one task before spreading out the next.']],
  mono:[
    ['GPU|Entraîne le modèle par défaut|Le batch occupe sa VRAM','CPU|Relit les sauvegardes pour les tests|Utilise la RAM du système','Le GPU écrit au tableau. Le CPU relit une copie sur papier sans occuper le tableau.'],
    ['GPU|Trains by default|The batch uses VRAM','CPU|Checks saved checkpoints|Uses system RAM','The GPU writes on the board. The CPU reviews a paper copy without taking up board space.']],
  machine:[
    ['Carte principale|Calcule les mises à jour|Doit pouvoir loger le travail en cours','Carte auxiliaire|Prend en charge des tests compatibles|Sa mémoire reste séparée','Deux bureaux permettent de travailler en parallèle. Un grand plan doit encore tenir sur le bureau où tu le déplies.'],
    ['Main GPU|Computes updates|Needs space for active work','Auxiliary GPU|Handles supported checks|Its memory stays separate','Two desks allow parallel work. A large map still has to fit on the desk where you unfold it.']],
  architecture:[
    ['Plus de couches|Davantage de transformations successives|Chaque pas demande plus de calcul','Plus de largeur|Plus d’information par position|Plus de poids et de mémoire','Les couches sont des relectures successives. La largeur représente la place pour prendre des notes à chaque mot.'],
    ['More layers|More successive transformations|Each step costs more compute','More width|More information per position|More weights and memory','Layers are successive reviews. Width is the space available for notes at each word.']],
  experts:[
    ['Plus de couches|Plus de relectures|Calcul plus long','Plus d’experts|Plus de spécialistes disponibles|Plus de poids à stocker','Top-K plus élevé|Plus de spécialistes par token|Plus de calcul et de transferts possibles','Spécialistes plus larges|Plus de capacité par expert|Chaque expert actif coûte davantage','Un journal peut employer 64 spécialistes et en consulter seulement deux par phrase. Recruter et consulter sont deux dépenses différentes.'],
    ['More layers|More reviews|Longer computation','More experts|More specialists available|More weights to store','Higher Top-K|More specialists per token|More compute and potential transfers','Wider specialists|More capacity per expert|Each active expert costs more','A newspaper can employ 64 specialists and consult only two per sentence. Hiring and consulting are different expenses.']],
  memoire:[
    ['Standard|Évite la pagination INT4|Vérifier la place sur la carte','INT4 en RAM|Transfère les experts depuis la mémoire vive|Besoin de RAM et de sauvegardes disque','INT4 sur disque|Limite la RAM utilisée|Plus de lectures et d’écritures','La carte est ton bureau, la RAM une étagère et le disque une réserve. Aller chercher un dossier plus loin prend du temps.'],
    ['Standard|Avoids INT4 paging|Check available GPU memory','INT4 in RAM|Transfers experts from system memory|Needs RAM and disk checkpoints','INT4 on disk|Limits RAM use|More disk reads and writes','The GPU is your desk, RAM a nearby shelf and disk a storage room. Fetching a folder from farther away takes time.']],
  transferts:[
    ['Petite tranche|Moins d’experts chargés ensemble|Pic mémoire réduit','Grand cache|Garde plus d’experts à proximité|Moins de transferts possibles, plus de VRAM','Préchargement|Anticipe la prochaine tranche|Peut réduire l’attente','La tranche est la pile de livres portée en une fois. Le cache est la place réservée sur la table pour les garder.'],
    ['Small group|Loads fewer experts together|Lower peak memory','Large cache|Keeps more experts nearby|Potentially fewer transfers, more VRAM','Prefetch|Prepares the next group|May reduce waiting','Group size is how many books you carry at once. Cache size is how much desk space you reserve for them.']],
  sauvegarde:[
    ['Sauvegarder souvent|Moins de travail à refaire en cas de panne|Plus d’écritures','Espacer les sauvegardes|Moins de copies|Plus de progrès à perdre','Comme dans un jeu, tu reprends à la dernière sauvegarde terminée. Une copie encore en cours ne suffit pas.'],
    ['Save often|Less work to repeat after failure|More writes','Save less often|Fewer copies|More progress at risk','Like a game, you resume at the last completed save. A copy still being written does not count.']],
  joint:[
    ['Gel strict|Seul le nouvel étage apprend|Les poids précédents restent fixes','Automatique|Le voisin peut participer en fin de phase|Dépend de la mémoire disponible','Manuel|Tu fixes la durée commune|Ces pas sont inclus dans le budget','Un nouvel éditeur apprend d’abord seul. En consolidation, son voisin peut aussi réviser sa copie pour mieux travailler avec lui.'],
    ['Strict freeze|Only the new stage learns|Previous weights stay fixed','Automatic|Its neighbor may join near the end|Depends on available memory','Manual|You set the joint duration|These steps count toward the budget','A new editor learns alone at first. During consolidation the previous editor can also revise their work so the two fit together.']],
  film:[
    ['Entraînement|Compare la prédiction au texte attendu|Ajuste les poids autorisés','Génération|Choisit la suite token par token|Laisse les poids inchangés','Répétition avec le professeur ou spectacle devant le public. L’animation montre les gestes, sans chronométrer la machine.'],
    ['Training|Compares predictions with the target|Updates eligible weights','Generation|Chooses one token at a time|Leaves weights unchanged','Think rehearsal with a teacher versus live performance. The animation shows the actions without timing your machine.']],
  bilan:[
    ['Poids repris|Connaissances issues du checkpoint|Peuvent encore évoluer si dégelés','Poids neufs|Initialisation sans apprentissage préalable|Besoin d’exemples pour devenir utiles','Le plan indique quelles pièces sont déjà construites. Il ne dit pas encore si les nouveaux occupants sauront travailler ensemble.'],
    ['Loaded weights|Knowledge from a checkpoint|May still change if unfrozen','Fresh weights|No prior training|Need examples to become useful','A floor plan shows which rooms already exist. It cannot tell you how well the new occupants will work together.']],
  confirme:[
    ['Conserver|Utilise le corpus sélectionné|Pas de mélange supplémentaire','Changer de source|Rouvre le choix des textes|Vérifier le nouveau chemin','Une caisse de livres a déjà été préparée. La remplacer change les lectures du cours.'],
    ['Keep|Uses the selected corpus|No extra blend','Change source|Reopens data selection|Check the new path','A box of books has already been packed. Replacing it changes the reading list.']],
  recits:[
    ['Plus de scènes construites|Exerce le suivi des indices|Moins de variété à volume fixe','Plus de récits naturels|Diversifie les styles|Moins de situations contrôlées','Alterner dictées et romans permet de travailler un point précis tout en découvrant plusieurs styles.'],
    ['More designed scenes|Practices tracking clues|Less variety at fixed volume','More natural stories|Varies writing styles|Fewer controlled cases','Alternate spelling exercises with novels to focus on specific skills while seeing different styles.']],
  source:[
    ['Dossier local|Lit train.txt et validation.txt|Pratique pour réutiliser un corpus','Fichiers|Choix direct des fichiers|Vérifier les chemins','Hugging Face|Accède à un dépôt distant|Dépend du réseau et des accès','Tu peux travailler avec tes livres, choisir des feuilles séparées ou emprunter à la bibliothèque en ligne.'],
    ['Local folder|Reads train.txt and validation.txt|Useful for reusing a corpus','Files|Choose files directly|Check paths','Hugging Face|Reads a remote repository|Depends on network and access','Use your own books, pick individual sheets or borrow from an online library.']],
  dialogues:[
    ['Réponses courtes|Enseignent le ton et la concision|Risque de formules répétées','Plusieurs tours|Montrent comment réutiliser un indice|Demandent plus de contexte','Apprendre à dire bonjour est un exercice. Se rappeler ce que la personne a dit au tour précédent en est un autre.'],
    ['Short replies|Teach tone and brevity|Risk of repeated formulas','Multiple turns|Show how to reuse clues|Need more context','Learning to say hello is one exercise. Remembering what someone said last turn is another.']],
  depot:[
    ['Suggestion|Renseigne un dépôt connu|Vérifier sa langue','Identifiant saisi|Choisit un autre dépôt|Vérifier la colonne et les droits','Le nom du dépôt est la cote du livre. Il faut encore ouvrir la bonne édition et la bonne rubrique.'],
    ['Suggestion|Fills in a known repository|Check its language','Typed identifier|Selects another repository|Check column and permissions','A repository name is a library reference. You still need the right edition and section.']],
  recette:[
    ['Source unique|Style plus uniforme|Moins de diversité','Plusieurs sources|Exposition plus variée|Chaque source reçoit une part du budget','Ajouter une matière à un emploi du temps fixe laisse moins d’heures aux autres.'],
    ['Single source|More uniform style|Less variety','Several sources|More diverse exposure|Each gets part of the budget','Adding a subject to a fixed timetable leaves fewer hours for other subjects.']],
  fenetres:[
    ['Regrouper|Un autre texte peut occuper la place libre|Plus de texte utile par fenêtre','Séparer|Un document à la fois|Les places restantes peuvent être perdues','Sur une étagère de 1 024 places, un livre de 224 places en laisse 800. Le regroupement permet d’y commencer un autre livre.'],
    ['Pack|Another text can fill the gap|More useful text per window','Separate|One document at a time|Remaining space can go unused','On a shelf with 1,024 slots, a 224-slot book leaves 800 free. Packing lets you start another book there.']],
  unite:[
    ['Tokens|Vise une part du volume lu|Les longs textes pèsent plus','Documents|Vise une part du nombre de textes|Les longueurs peuvent déséquilibrer le volume','Un roman et une carte postale comptent chacun pour un document. Compter les pages donne un autre partage.'],
    ['Tokens|Targets a share of reading volume|Long texts carry more weight','Documents|Targets a share of text count|Lengths can skew the volume','A novel and a postcard each count as one document. Counting pages produces a different split.']],
  langue:[
    ['Toutes|Garde aussi les textes incertains|Meilleur choix pour le multilingue','Une langue|Écarte les textes classés ailleurs|Risque de perdre des textes courts','Un bibliothécaire trie les livres en lisant quelques mots. Il peut se tromper devant une formule ou un titre très court.'],
    ['All|Keeps uncertain texts too|Useful for multilingual data','One language|Excludes other classifications|May lose short texts','A librarian sorts books by reading a few words. A formula or very short title can be misleading.']],
  relecture:[
    ['Recommencer|Maintient mieux les proportions|Répète les petites sources','Attendre|Limite les relectures immédiates|Les proportions peuvent dériver','Quand un élève finit sa brochure avant les autres, il peut la relire ou attendre que le groupe finisse le manuel.'],
    ['Restart|Better preserves proportions|Repeats smaller sources','Wait|Limits immediate repetition|Shares may drift','A student who finishes a booklet early can reread it or wait for the group to finish the textbook.']],
  doublons:[
    ['Activer|Écarte les copies récentes|Diversifie les textes lus','Désactiver|Conserve les répétitions|Les passages fréquents pèsent davantage','C’est un registre des derniers livres empruntés. Une copie ancienne peut passer quand elle sort du registre.'],
    ['On|Rejects recent copies|Varies the texts read','Off|Keeps repetitions|Frequent passages carry more weight','It is a log of recently borrowed books. An older copy may slip through once it leaves the log.']],
  variantes:[
    ['Activer|Compare aussi les formulations proches|Plus de travail CPU','Désactiver|Laisse passer les variantes|Préserve les petites différences','Deux éditions du même article peuvent ne différer que par une date. Cette date peut pourtant être importante.'],
    ['On|Also checks similar wording|More CPU work','Off|Keeps variants|Preserves small differences','Two editions of an article may differ only by a date. That date could still matter.']],
  score:[
    ['Aucun|Ne trie pas par note|Conserve les formats atypiques','Adapté au domaine|Cherche des indices propres au contenu|Utile pour un mélange','Récits ou explications|Favorise certains indices en français|Peut écarter d’autres styles','Un correcteur repère les connecteurs et la structure. Une rédaction bien présentée peut pourtant contenir une erreur.'],
    ['None|No score filter|Keeps unusual formats','Domain aware|Looks for content-specific clues|Useful for a blend','Stories or explanations|Favors certain French cues|May reject other styles','A grader notices structure and linking words. A well-presented essay can still contain mistakes.']],
  seuil:[
    ['Seuil bas|Laisse passer plus de textes|Qualité plus variable','Seuil haut|Exige davantage d’indices|Moins de textes disponibles','La note minimale à un examen ne fixe pas le pourcentage de reçus. Tout dépend des copies.'],
    ['Low threshold|Admits more texts|Quality varies more','High threshold|Requires stronger evidence|Fewer texts available','An exam pass mark does not determine the pass rate. It depends on the papers.']],
  filtre:[
    ['Activer|Limite certains contenus parasites|Risque de perdre des formules','Désactiver|Conserve les formats courts|Peut garder davantage de bruit','Un tamis retient les gros morceaux mais peut laisser filer des pépites. Vérifie ce qui disparaît.'],
    ['On|Limits some unwanted content|May discard formulas','Off|Keeps short formats|May retain more noise','A sieve catches large pieces but can lose small nuggets. Check what falls through.']],
  composition:[
    ['Garder|Réutilise le mélange actuel|Aucune proportion à saisir','Personnaliser|Ajoute des étapes de réglage|Vérifier puis appliquer les poids','Tu peux suivre le programme commun ou donner à chaque classe une liste de lectures différente.'],
    ['Keep|Reuses the current blend|No shares to enter','Customize|Adds setup steps|Review and apply weights','Follow a shared curriculum or give each class its own reading list.']],
  etages:[
    ['Commun|Même recette par défaut|Comparaison plus simple','Par étage|Change les sources du niveau ciblé|Dépend du mode d’exécution','Chaque relecteur peut étudier les mêmes pages ou recevoir ses propres exercices lorsque les étapes sont séparées.'],
    ['Shared|Same default recipe|Easier comparison','Per stage|Changes sources for a specific stage|Depends on execution mode','Reviewers can study the same pages or get individual exercises when stages run separately.']],
  domaines:[
    ['Augmenter un poids|Accorde plus de place à un domaine|Réduit la part relative des autres','Mettre à zéro|Retire ce domaine du mélange concerné|Ne retire pas ses acquis du modèle','Les poids partagent un gâteau. Une part plus grande laisse moins de gâteau aux autres.'],
    ['Raise a weight|Gives a subject more room|Reduces other relative shares','Set to zero|Excludes it from this blend|Does not erase prior learning','Weights divide a cake. A larger slice leaves less for everyone else.']],
  extraits:[
    ['Examiner|Contrôle la langue et le format|Échantillon limité','Passer|Évite la lecture de contrôle|Les erreurs restent possibles','Feuilleter quelques pages permet de repérer une mauvaise édition sans garantir la qualité du livre entier.'],
    ['Preview|Check language and format|Limited sample','Skip|Avoids a preview read|Mistakes may go unnoticed','Skimming a few pages can reveal a wrong edition without guaranteeing the quality of the whole book.']],
  verification:[
    ['Même graine|Aide à reproduire le tirage|Garder aussi les mêmes données','Autre graine|Change certains tirages|Permet de vérifier la stabilité','Rejouer le même mélange de cartes suppose de repartir du même paquet dans le même ordre.'],
    ['Same seed|Helps replay sampling|Keep the data identical too','Different seed|Changes some draws|Helps check stability','Repeating a shuffle requires the same deck in the same starting order.']],
  lot:[
    ['Petit batch|Moins de mémoire par pas|Plus de corrections à volume fixe','Grand batch|Plus de fenêtres par pas|Moins de corrections à volume fixe','Un professeur peut corriger après chaque copie ou après une pile entière. La pile change la fréquence du retour.'],
    ['Small batch|Less memory per step|More updates for the same volume','Large batch|More windows per step|Fewer updates for the same volume','A teacher can give feedback after every paper or after a whole stack. Stack size changes feedback frequency.']],
  pas:[
    ['Moins de pas|Essai rapide|Moins de corrections','Plus de pas|Plus d’occasions d’apprendre|Plus de temps et de relectures possibles','Allonger un cours ne crée pas de nouveaux exercices. Avec un petit manuel, l’élève peut revoir les mêmes pages.'],
    ['Fewer steps|Quick trial|Fewer updates','More steps|More learning opportunities|More time and possible repetition','A longer course does not create new exercises. With a small textbook the student may revisit the same pages.']],
  passages:[
    ['Automatique|Calcule les pas selon les fenêtres et le batch|Ajuste aussi la validation','Manuel|Tu fixes les pas et la validation|Vérifie les relectures après un changement de batch','Un passage correspond à parcourir le cahier. En manuel tu choisis le nombre de séances, même si le cahier se termine avant.'],
    ['Automatic|Calculates steps from windows and batch|Also adjusts validation','Manual|You set steps and validation|Recheck repeats after changing batch size','One pass covers the workbook. Manual mode sets the number of sessions even if the workbook runs out sooner.']],
  lr:[
    ['Taux bas|Petites corrections|Progrès parfois lents','Taux élevé|Grandes corrections|Risque de dégrader les acquis','Comme le volant d’une voiture, une petite correction ajuste la trajectoire. Un grand coup peut te faire dépasser le virage.'],
    ['Low rate|Small adjustments|Progress may be slow','High rate|Large adjustments|May damage existing skills','Like steering a car, small corrections adjust your path. A sharp turn can overshoot.']],
  validation:[
    ['Petit intervalle|Contrôles fréquents|Détecte plus vite une dégradation','Grand intervalle|Moins de pauses de mesure|Une dégradation peut durer plus longtemps','Un contrôle sur des exercices inédits indique si l’élève sait réutiliser sa leçon. Répéter le corrigé ne suffit pas.'],
    ['Short interval|Frequent checks|Detects deterioration sooner','Long interval|Fewer evaluation pauses|Deterioration can go unnoticed longer','A quiz with unseen exercises checks whether the student can apply the lesson beyond memorizing the answer key.']],
  correction:[
    ['Locale|Chaque étage corrige sa prédiction|Le retour reste local','Globale|L’erreur finale remonte les étages reliés|Peut exiger mémoire ou recalcul','Un rédacteur peut recevoir une note pour sa page ou revoir sa page en fonction du résultat du livre entier.'],
    ['Local|Each stage corrects its prediction|Feedback stays local','Global|Final error flows across connected stages|May need memory or recomputation','An author can get a grade for one page or revise that page based on the whole book.']],
  economie:[
    ['Recalcul|Conserve moins de résultats intermédiaires|Refait une partie du calcul','Déchargement RAM|Libère de la mémoire GPU|Ajoute des transferts','Pour libérer le bureau, tu peux refaire un brouillon plus tard ou le ranger dans une armoire.'],
    ['Recompute|Stores fewer intermediate results|Repeats some computation','RAM offload|Frees GPU memory|Adds transfers','Clear a desk by recreating rough work later or filing it in a cabinet.']],
  ciblage:[
    ['Tout entraîner|Tous les étages autorisés évoluent|Plus de travail','Geler une partie|Préserve les poids ciblés|Limite leur adaptation','Pour réviser un manuel, tu peux rouvrir chaque chapitre ou en verrouiller certains avant la relecture.'],
    ['Train all|All eligible stages adapt|More work','Freeze some|Preserves selected weights|Limits adaptation','When revising a textbook, reopen every chapter or lock some before editing.']],
  contexte:[
    ['Réinjecter|Ajoute la représentation initiale|Accès direct au point de départ','Désactiver|Transmet le travail du voisin|Les indices passent par les étages successifs','Un relecteur reçoit soit le brouillon seul, soit aussi la consigne originale.'],
    ['Reinject|Adds the initial representation|Direct access to the starting point','Off|Passes on the previous output|Clues travel through successive stages','A reviewer gets the draft alone or also gets the original assignment.']],
  sortie:[
    ['Contrôleur|Estime si une sortie précoce est possible|Peut éviter des calculs en génération','Parcours complet|Consulte tous les étages|Conserve la dernière prédiction','Un correcteur peut rendre une copie tôt s’il prévoit que les autres seront d’accord. L’accord ne garantit pas une bonne réponse.'],
    ['Controller|Estimates when to exit early|May save computation during generation','Full depth|Uses every stage|Keeps the final prediction','A reviewer can return work early if others are likely to agree. Agreement does not guarantee correctness.']],
  jury:[
    ['Dernier étage|Utilise sa prédiction|Référence pour comparer','Arbitre|Combine plusieurs prédictions|Demande une calibration et un contrôle','Un jury peut pondérer plusieurs avis. Si tous font la même erreur, le vote peut aussi se tromper.'],
    ['Final stage|Uses its prediction|Baseline for comparison','Arbiter|Combines several predictions|Requires calibration and evaluation','A jury can weigh several opinions. When everyone makes the same mistake, the vote can be wrong too.']],
  vitesse:[
    ['AdamW|Conserve deux historiques de correction|Consomme davantage de mémoire','États compressés|Réduisent la place occupée|Peuvent modifier la précision et la vitesse','Un entraîneur peut conserver des notes détaillées ou un résumé. Le résumé prend moins de place mais perd des nuances.'],
    ['AdamW|Tracks two update statistics|Uses more memory','Compressed states|Reduce storage|Can affect precision and speed','A coach can keep detailed notes or a summary. The summary saves space but loses some nuance.']],
  gpu:[
    ['Standard|Utilise les opérations habituelles|Point de comparaison','Optimisé|Utilise des calculs spécialisés compatibles|Gain à mesurer sur ta carte','Un outil spécialisé peut gagner du temps sur la bonne pièce. Compare la durée pour le même travail.'],
    ['Standard|Uses regular operations|Baseline for comparison','Optimized|Uses supported specialized operations|Measure gains on your GPU','A specialized tool can save time on the right part. Compare timings for the same job.']],
  cout:[
    ['Coût nul|Aucun tarif machine comptabilisé|Le temps et l’électricité restent réels','Tarif horaire|Multiplie la durée estimée par le prix|Dépend du débit réel','Comme un taxi facturé à l’heure, le coût dépend du temps réellement passé sur la route.'],
    ['Zero rate|No machine fee counted|Time and electricity still matter','Hourly rate|Multiplies estimated time by price|Depends on actual throughput','Like a taxi billed by the hour, cost depends on actual travel time.']],
  final:[
    ['Retour|Permet de corriger les choix|Vérifier les nouvelles estimations','Lancer|Démarre le travail après les contrôles|Utilise le matériel et le budget choisis','Avant de démarrer la presse, vérifie le manuscrit, les réglages et le nombre de copies.'],
    ['Back|Revise your choices|Check the new estimates','Start|Begins work after checks|Uses selected hardware and budget','Before running a printing press, check the manuscript, settings and copy count.']]
};

function comparerDecision(page,id,c,avis){
  const en=document.documentElement.lang==='en',t=(fr,anglais)=>en?anglais:fr;
  const nombre=x=>Number(x).toLocaleString(en?'en-US':'fr-FR',{maximumFractionDigits:2});
  const o=c.atelier_corpus,mode=form.elements.mode.value;
  let cle=id;
  if(id==='machine'&&avis?.cartes?.length<2)cle=avis.cartes.length?'mono':'cpuSeul';
  if(id==='base'&&mode==='nouveau')cle='profil';
  if(id==='architecture'&&c.experts)cle='experts';
  if(page===3&&id==='memoire')cle='economie';
  if(id==='pas'&&!$('sft-auto-zone').hidden)cle='passages';
  let titres=[t('Choix','Choice'),t('Ce qui change','What changes'),t('À retenir','Keep in mind')];
  let lignes,image,colonne=-1,ligne=-1,exemple='';
  if(id==='lecture'){
    const hf=!!c.hf_dataset,dossier=!!c.data&&!c.train_file;
    const oui=t('Oui','Yes'),non=t('Non','No'),reglable=t('Au choix','Your choice');
    titres=[t('Fonction','Feature'),t('Case cochée','Checked'),t('Case décochée','Unchecked')];
    colonne=o?1:2;
    lignes=[
      [t('Lecture progressive','Streaming'),oui,hf?(c.streaming||/[,=]/.test(c.hf_dataset)?oui:t('Selon la source','Depends on source')):dossier?t('Dès 256 Mio','From 256 MiB'):non],
      [t('Regrouper les textes','Pack documents'),reglable,dossier?t('Automatique dès 256 Mio','Automatic from 256 MiB'):t('Lecteur standard','Default reader')],
      [t('Écarter les doublons','Remove duplicates'),reglable,non],
      [t('Filtrer par qualité','Filter by quality'),reglable,non],
      [t('Sélectionner la langue','Select language'),reglable,non],
      [t('Recettes par étage','Per-stage blends'),hf?reglable:t('Source locale unique','Single local source'),non]
    ];
    image=t('Le modèle est un élève et le corpus une bibliothèque. Sans l’atelier, il suit la lecture prévue. Avec l’atelier, un bibliothécaire peut organiser les lectures et retirer des copies. Tu choisis ses consignes ensuite.','The model is a student and the corpus is a library. Without the workshop, the student follows the default reading plan. With it, a librarian can organize the reading and remove copies. You set the rules next.');
    exemple=dossier?t('Le seuil porte sur train.txt et validation.txt réunis. Au-delà, même case décochée, Synchro remplit les fenêtres en flux pour éviter de charger tout le dossier en RAM.','The threshold counts train.txt and validation.txt together. At that size even unchecked, Synchro packs windows while streaming to avoid loading the entire folder into RAM.'):t('Ces options agissent pendant la lecture. Elles ne réécrivent pas les fichiers et ne relancent pas la Fabrique.','These options affect reading. They do not rewrite files or restart the corpus builder.');
  }else{
    const texte=explicationsDecisions[cle]?.[Number(en)];
    if(!texte)return '';
    lignes=texte.slice(0,-1).map(s=>s.split('|'));
    image=texte.at(-1);
    const cases={fenetres:'packing',relecture:'recycler',doublons:'dedup',variantes:'proches',filtre:'qualite'};
    if(o&&cases[id])ligne=o[cases[id]]?0:1;
    if(o&&id==='langue')ligne=o.langue==='toutes'?0:1;
    if(o&&id==='unite')ligne=o.unite==='tokens'?0:1;
    if(o&&id==='score')ligne=!o.pedagogie||o.pedagogie==='non'?0:o.pedagogie==='domaine'?1:2;
    if(id==='strategie')ligne=['nouveau','resume','ajouter_etage','finetune','greffe'].indexOf(mode);
    if(id==='source')ligne=c.hf_dataset?2:c.train_file?1:c.data?0:-1;
    if(cle==='memoire'){
      ligne=['standard','ram','disque'].indexOf(c.stockage);
      if(c.reprise_pages){lignes.shift();ligne--;}
    }
    if(id==='joint')ligne=$('joint-int4').value==='manuel'?2:$('joint-int4').value==='0'?0:1;
    if(cle==='passages')ligne=$('sft-auto').checked?0:1;
    if(id==='correction')ligne=c.profondeur===1?0:c.profondeur===0?1:-1;
    if(id==='contexte')ligne=c.contexte_direct?0:1;
    if(id==='sortie')ligne=c.controleur_auto?0:1;
    if(id==='gpu'&&c.kernels)ligne=c.kernels.mode==='standard'?0:c.kernels.mode==='optimise'?1:-1;
    if(id==='architecture'){
      const a=c.construction_int4?.ajout;
      const experts=a?.experts??c.experts,k=a?.top_k??c.top_k;
      if(experts>0&&(a||!c.experts_etages?.length))exemple=(a?t('Nouvel étage · ','New stage · '):'')+k+t(' spécialistes consultés sur ',' specialists used out of ')+experts+t(' par token et par couche à experts.',' per token in each expert layer.');
    }
    if(id==='cout')ligne=+c.cout_h>0?1:0;
    if(id==='fenetres')image=t('Chaque texte est un livre. Sur une étagère de ','Each text is a book. On a shelf with ')+nombre(c.contexte)+t(' places, un livre de ',' slots, a book taking ')+nombre(Math.min(224,c.contexte))+t(' places en laisse ',' slots leaves ')+nombre(Math.max(0,c.contexte-224))+t(' pour le suivant.',' for the next one.');
    if(id==='unite')exemple=t('À 20 %, vise environ ','At 20%, aim for roughly ')+(ligne===0?t('20 tokens sur 100.','20 tokens out of 100.'):t('20 documents sur 100.','20 documents out of 100.'));
    if(id==='seuil')exemple=t('Score minimal actuel · ','Current minimum score · ')+nombre(o?.seuil)+'/100';
    if(id==='lot'||id==='pas')exemple=nombre(c.pas)+t(' pas × ',' steps × ')+nombre(c.batch)+t(' fenêtres = ',' windows = ')+nombre(c.pas*c.batch)+t(' fenêtres prévues pour cette phase, relectures incluses.',' planned windows for this phase, including repeats.');
    if(id==='validation')exemple=t('Contrôle tous les ','Check every ')+nombre(c.report)+t(' pas. Sur ',' steps. Over ')+nombre(c.pas)+t(' pas, cela représente environ ',' steps, that is about ')+nombre(Math.floor(c.pas/c.report))+t(' intervalles complets.',' full intervals.');
    if(id==='sauvegarde'&&c.stockage==='disque')exemple=t('Sur disque, chaque paquet déclenche une écriture. Règle sa taille dans Budget.','On disk each group triggers a write. Adjust its size under Budget.');
    if(id==='correction'&&c.construction_int4)exemple=t('La construction progressive impose ici une correction locale. La passe globale se prépare après la sauvegarde.','Progressive construction requires local updates here. Set up a global pass after saving.');
  }
  const marque=t('Choix actuel','Current choice');
  const cellule=(val,actif)=>esc(val)+(actif?'<small>✓ '+marque+'</small>':'');
  return (avis?conseilAtelier(page,id,c,avis,en):'')+'<div class="decision-guide"><div class="table-decision"><table><thead><tr>'+
    titres.map((v,i)=>'<th scope="col" class="'+(colonne===i?'actuel':'')+'">'+cellule(v,colonne===i)+'</th>').join('')+
    '</tr></thead><tbody>'+lignes.map((r,j)=>'<tr class="'+(ligne===j?'actuel':'')+'"><th scope="row">'+cellule(r[0],ligne===j)+'</th>'+
    r.slice(1).map((v,i)=>'<td class="'+(colonne===i+1?'actuel':'')+'">'+esc(v)+'</td>').join('')+'</tr>').join('')+
    '</tbody></table></div>'+(exemple?'<p class="decision-exemple">'+esc(exemple)+'</p>':'')+
    '<p class="decision-image"><b>'+t('Pour te le représenter','Picture it')+'</b> '+esc(image)+'</p></div>';
}
