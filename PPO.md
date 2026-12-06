# **Du Policy Gradient à PPO : construction mathématique et intuition**

Pour comprendre véritablement PPO (*Proximal Policy Optimization*), il ne faut pas commencer par sa fonction de perte. Il faut comprendre pourquoi chaque composante de l'algorithme a été introduite, quel problème elle cherche à résoudre, et quelles nouvelles difficultés elle introduit.

Nous allons donc reconstruire toute la démarche, en partant du problème d'optimisation initial, jusqu'à l'algorithme PPO-Clip utilisé en pratique.

# **PARTIE I — Policy Gradient et REINFORCE**

## **1. Formulation du problème de Reinforcement Learning**

Considérons un Markov Decision Process (MDP) :

\\[ \mathcal M=(\mathcal S,\mathcal A,P,r,\gamma,\mu_0). \\]

Dans lequel :

| Élément             | Signification                   |
| ------------------- | ------------------------------- |
| \\(\mathcal S\\)    | Espace des états                |
| \\(\mathcal A\\)    | Espace des actions              |
| \\(P(s'\mid s,a)\\) | Dynamique de transition         |
| \\(r(s,a)\\)        | Fonction de récompense moyenne  |
| \\(\gamma\\)        | Discount factor                 |
| \\(\mu_0\\)         | Distribution des états initiaux |

Nous disposons d'une politique stochastique paramétrée par un réseau de neurones :

\\[ \pi\_\theta(a\mid s). \\]

Le réseau prend en entrée un état et produit une distribution de probabilité sur les actions.

À chaque instant :

\\[ a_t\sim\pi\_\theta(\cdot\mid s_t). \\]

Puis l'environnement génère :

\\[ s\_{t+1}\sim P(\cdot\mid s_t,a_t) \\]

et une récompense \\(r_t\\).

En répétant ces opérations, nous obtenons une trajectoire :

\\[ \tau=(s_0,a_0,r_0,s_1,a_1,r_1,\ldots,s_T). \\]

Le retour total actualisé est :

\\[ R(\tau)=\sum\_{t=0}^{T-1}\gamma^tr_t. \\]

Notre objectif est de trouver les paramètres \\(\theta\\) qui maximisent le retour espéré :

\\[ \boxed{ \theta^\*=\arg\max\_\theta J(\theta) } \\]

avec :

\\[ \boxed{ J(\theta)=\mathbb E\_{\tau\sim p\_\theta}[R(\tau)] } \\]

Le Policy Gradient consiste à résoudre ce problème directement dans l'espace des paramètres de la politique.

Contrairement au Q-Learning, par exemple, nous n'essayons pas d'abord de construire une fonction \\(Q^\*\\) pour en déduire une politique optimale. Nous optimisons directement la politique.

## **2. Pourquoi ne peut-on pas simplement appliquer la descente de gradient ?**

Dans un problème de Supervised Learning, nous avons généralement :

\\[ \mathcal L(\theta)= \mathbb E\_{(x,y)\sim p\_{\text{data}}} [\ell(f\_\theta(x),y)]. \\]

La distribution des données est fixée.

Nous pouvons donc écrire :

\\[ \nabla\_\theta\mathcal L(\theta)= \mathbb E\_{p\_{\text{data}}} [\nabla\_\theta\ell(f\_\theta(x),y)]. \\]

Mais en Reinforcement Learning :

\\[ J(\theta)=\mathbb E\_{\tau\sim p\_\theta}[R(\tau)]. \\]

Ce n'est plus simplement la fonction à l'intérieur de l'espérance qui dépend de \\(\theta\\). C'est la distribution elle-même.

**Supervised Learning**

\\[ \mathbb E\_{x\sim p(x)}[f\_\theta(x)] \\]

Le modèle change, mais la distribution des données reste fixe.

**Reinforcement Learning**

\\[ \mathbb E\_{\tau\sim p\_\theta(\tau)}[R(\tau)] \\]

Modifier la politique modifie la distribution des expériences.

On ne peut donc pas simplement écrire :

\\[ \nabla\_\theta J(\theta) = \mathbb E\_{p\_\theta}[\nabla\_\theta R(\tau)]. \\]

Pour une trajectoire fixée, \\(R(\tau)\\) ne dépend pas directement de \\(\theta\\), dans le cadre standard que nous considérons.

Ce qui dépend de \\(\theta\\), c'est la probabilité d'obtenir cette trajectoire.

Nous devons donc dériver cette probabilité.

## **3. Démonstration du Policy Gradient**

La probabilité d'une trajectoire s'écrit :

\\[ \boxed{ p\_\theta(\tau) = \mu_0(s_0) \prod\_{t=0}^{T-1} \pi\_\theta(a_t\mid s_t) P(s\_{t+1}\mid s_t,a_t) } \\]

Pour alléger les notations, les récompenses aléatoires éventuelles sont absorbées dans la dynamique de l'environnement.

Reprenons notre objectif :

\\[ J(\theta)= \int p\_\theta(\tau)R(\tau)d\tau. \\]

En dérivant :

\\[ \nabla\_\theta J(\theta)= \int \nabla\_\theta p\_\theta(\tau) R(\tau)d\tau. \\]

Nous utilisons maintenant le **Log-Derivative Trick** :

\\[ \nabla\_\theta\log p\_\theta(\tau) = \frac{\nabla\_\theta p\_\theta(\tau)} {p\_\theta(\tau)}. \\]

Donc :

\\[ \nabla\_\theta p\_\theta(\tau) = p\_\theta(\tau)\nabla\_\theta\log p\_\theta(\tau). \\]

En substituant :

\\[ \begin{aligned} \nabla\_\theta J(\theta) &=\int p\_\theta(\tau) \nabla\_\theta\log p\_\theta(\tau) R(\tau)d\tau\\\ &=\mathbb E\_{\tau\sim p\_\theta} [R(\tau)\nabla\_\theta\log p\_\theta(\tau)]. \end{aligned} \\]

Calculons maintenant le logarithme de la probabilité d'une trajectoire :

\\[ \begin{aligned} \log p\_\theta(\tau) =&\log\mu_0(s_0)\\\ &+\sum\_{t=0}^{T-1}\log\pi\_\theta(a_t\mid s_t)\\\ &+\sum\_{t=0}^{T-1}\log P(s\_{t+1}\mid s_t,a_t). \end{aligned} \\]

Puisque la dynamique de l'environnement et la distribution initiale ne dépendent pas de \\(\theta\\) :

\\[ \nabla\_\theta\log p\_\theta(\tau) = \sum\_{t=0}^{T-1} \nabla\_\theta\log\pi\_\theta(a_t\mid s_t). \\]

Finalement :

\\[ \boxed{ \nabla\_\theta J(\theta) = \mathbb E\_{\tau\sim p\_\theta} \left[ R(\tau) \sum\_{t=0}^{T-1} \nabla\_\theta\log\pi\_\theta(a_t\mid s_t) \right] } \\]

Ce résultat est fondamental.

**Nous venons d'obtenir une expression du gradient qui ne nécessite pas de connaître la dynamique&#x20;**\\(P\\)**&#x20;du MDP.**

Il nous suffit de savoir :

- Échantillonner des trajectoires en interagissant avec l'environnement.
- Observer les récompenses.
- Calculer les log-probabilités et leurs gradients.

C'est pourquoi il s'agit d'une approche *Model-Free*.

## **4. REINFORCE : estimation Monte Carlo du gradient**

Nous ne pouvons généralement pas calculer analytiquement l'espérance précédente.

Nous allons donc collecter \\(N\\) trajectoires :

\\[ \tau_1,\ldots,\tau_N \overset{\text{i.i.d.}}{\sim}p\_\theta. \\]

Nous construisons l'estimateur Monte Carlo :

\\[ \boxed{ \hat g_N= \frac1N\sum\_{i=1}^N R(\tau_i) \sum\_{t=0}^{T-1} \nabla\_\theta\log\pi\_\theta(a\_{i,t}\mid s\_{i,t}) } \\]

Puis nous réalisons une montée de gradient :

\\[ \boxed{ \theta\leftarrow\theta+\alpha\hat g_N } \\]

C'est la forme initiale de REINFORCE.

### **4.1. Intuition du gradient**

Considérons une contribution individuelle :

\\[ \hat g_t=R(\tau) \nabla\_\theta\log\pi\_\theta(a_t\mid s_t). \\]

Si le retour est positif, l'algorithme effectue une mise à jour qui tend, au premier ordre, à augmenter la log-probabilité de l'action échantillonnée.

Si le retour est négatif, il tend à la diminuer.

Pour comprendre cela, considérons uniquement cette contribution :

\\[ \theta'=\theta+\alpha R\nabla\_\theta\log\pi\_\theta(a\mid s). \\]

Un développement de Taylor donne :

\\[ \begin{aligned} \log\pi\_{\theta'}(a\mid s) &\approx\log\pi\_\theta(a\mid s)\\\ &\quad+\alpha R \\|\nabla\_\theta\log\pi\_\theta(a\mid s)\\|^2. \end{aligned} \\]

Le signe du changement local dépend donc du signe de \\(R\\).

Naturellement, dans un batch contenant plusieurs actions, leurs gradients peuvent entrer en conflit.

### **4.2. Fonction de perte de REINFORCE**

En PyTorch, nous voulons généralement minimiser une loss. Nous utilisons donc :

\\[ \boxed{ \mathcal L\_{\text{REINFORCE}}(\theta) = -\frac1N\sum\_{i=1}^N \sum\_{t=0}^{T-1} R(\tau_i)\log\pi\_\theta(a\_{i,t}\mid s\_{i,t}) } \\]

Pour les trajectoires fixées qui viennent d'être collectées, dériver cette loss permet de retrouver l'estimateur du Policy Gradient, avec le signe opposé.

Attention : cette loss n'est pas la véritable fonction objectif \\(J(\theta)\\). C'est une fonction construite pour produire le gradient souhaité au point où les données sont collectées.

Cette distinction deviendra très importante lorsque nous passerons à PPO.

## **5. Premier problème de REINFORCE : une variance élevée**

Nous avons construit un estimateur du véritable gradient :

\\[ g(\theta)=\nabla\_\theta J(\theta). \\]

Mais quelle est la qualité statistique de cet estimateur ?

Posons :

\\[ Z_t=\nabla\_\theta\log\pi\_\theta(a_t\mid s_t) \\]

et :

\\[ Z(\tau)=\sum\_{t=0}^{T-1}Z_t. \\]

Notre estimateur devient :

\\[ \hat g_N=\frac1N\sum\_{i=1}^N R_iZ(\tau_i). \\]

### **5.1. Calcul du biais**

Par définition :

\\[ \operatorname{Bias}(\hat g_N) = \mathbb E[\hat g_N]-g(\theta). \\]

Or :

\\[ \begin{aligned} \mathbb E[\hat g_N] &=\frac1N\sum\_{i=1}^N \mathbb E[R_iZ(\tau_i)]\\\ &=\nabla\_\theta J(\theta). \end{aligned} \\]

Donc :

\\[ \boxed{\operatorname{Bias}(\hat g_N)=0} \\]

REINFORCE est un estimateur sans biais, sous les hypothèses usuelles de régularité.

### **5.2. Calcul de la variance**

Pour un paramètre scalaire \\(\theta\\), puisque les trajectoires sont indépendantes :

\\[ \operatorname{Var}(\hat g_N) = \frac1N\operatorname{Var}(RZ). \\]

Donc :

\\[ \boxed{ \operatorname{Var}(\hat g_N) = \frac1N \left[ \mathbb E\left[ R^2\left(\sum_t Z_t\right)^2 \right] -g(\theta)^2 \right] } \\]

En développant :

\\[ \begin{aligned} \operatorname{Var}(\hat g_N) =\frac1N\Bigg[ &\sum_t\mathbb E[R^2Z_t^2]\\\ &+2\sum\_{t\<u}\mathbb E[R^2Z_tZ_u]\\\ &-g(\theta)^2 \Bigg]. \end{aligned} \\]

Pour un réseau de neurones, \\(\theta\\) est vectoriel. Il faut alors considérer la matrice de covariance :

\\[ \boxed{ \operatorname{Cov}(\hat g_N) = \frac1N \left( \mathbb E[R^2ZZ^\top]-gg^\top \right) } \\]

Il existe plusieurs sources de variabilité : les actions échantillonnées, les transitions de l'environnement, les récompenses obtenues et les interactions entre les contributions temporelles.

La variance peut devenir particulièrement problématique lorsque les trajectoires sont longues.

Gradient réel

Gradients estimés

Être sans biais ne signifie pas être précis.

Il est parfaitement possible que :

\\[ \mathbb E[\hat g]=g \\]

alors que, pour une réalisation particulière :

\\[ \\|\hat g-g\\|\gg \\|g\\|. \\]

### **5.3. Conséquence sur l'entraînement**

Écrivons :

\\[ \hat g_k=g_k+\varepsilon_k \\]

avec :

\\[ \mathbb E[\varepsilon_k\mid\theta_k]=0. \\]

La mise à jour réelle est :

\\[ \theta\_{k+1} = \theta_k+\alpha g_k+\alpha\varepsilon_k. \\]

À proximité d'un optimum, le véritable gradient peut devenir très petit alors que le bruit reste important.

La mise à jour est alors potentiellement dominée par le bruit :

\\[ \theta\_{k+1}\approx\theta_k+\alpha\varepsilon_k. \\]

Une bonne politique peut ainsi être dégradée par des mises à jour défavorables.

Mise à jour idéale

Mise à jour excessive due à un gradient bruité

De plus, contrairement au Supervised Learning, la nouvelle politique détermine les futures données d'entraînement.

\\[ \theta_k \longrightarrow p\_{\theta_k}(\tau) \longrightarrow \hat g_k \longrightarrow \theta\_{k+1}. \\]

Une mauvaise mise à jour peut donc produire de mauvaises expériences, lesquelles rendent les futures mises à jour plus difficiles.

C'est notamment ce qui explique la sensibilité aux random seeds que nous avons étudiée précédemment.

### **5.4. Première solution naïve : augmenter le nombre de trajectoires**

Puisque :

\\[ \operatorname{Var}(\hat g_N) = \frac{\operatorname{Var}(\hat g_1)}{N}, \\]

nous pourrions simplement augmenter \\(N\\).

Mais pour diviser l'écart-type par 10, il faut multiplier le nombre de trajectoires par 100.

0 %30 %60 %90 %120 %141610040010 000

En robotique, dans les jeux complexes ou dans le post-training des LLMs, générer de nouvelles trajectoires peut être très coûteux.

Nous cherchons donc à construire de meilleurs estimateurs à partir d'une quantité comparable de données.

## **6. Première amélioration : Reward-to-Go**

Reprenons notre Policy Gradient :

\\[ g= \mathbb E\left[ \sum\_{t=0}^{T-1}Z_tR(\tau) \right]. \\]

Pour une action effectuée à l'instant \\(t\\), nous utilisons actuellement :

\\[ R(\tau)=\sum\_{k=0}^{T-1}\gamma^kr_k. \\]

Mais une action ne peut pas influencer les récompenses déjà obtenues dans le passé.

Nous décomposons le retour total :

\\[ R(\tau) = \underbrace{\sum\_{k=0}^{t-1}\gamma^kr_k}\_{P_t} + \underbrace{\sum\_{k=t}^{T-1}\gamma^kr_k}\_{\gamma^tG_t}. \\]

où :

\\[ G_t=\sum\_{k=t}^{T-1}\gamma^{k-t}r_k. \\]

Nous allons montrer que nous pouvons supprimer \\(P_t\\) sans introduire de biais.

### **6.1. Démonstration**

Considérons l'historique avant le choix de l'action \\(a_t\\) :

\\[ \mathcal H_t=(s_0,a_0,r_0,\ldots,s_t). \\]

Nous avons :

\\[ \begin{aligned} \mathbb E[Z_t\mid\mathcal H_t] &=\sum_a\pi\_\theta(a\mid s_t) \nabla\_\theta\log\pi\_\theta(a\mid s_t)\\\ &=\sum_a\nabla\_\theta\pi\_\theta(a\mid s_t)\\\ &=\nabla\_\theta\sum_a\pi\_\theta(a\mid s_t)\\\ &=\nabla\_\theta 1\\\ &=0. \end{aligned} \\]

C'est une propriété fondamentale de la *Score Function* :

\\[ \boxed{ \mathbb E\_{a\sim\pi\_\theta(\cdot\mid s)} [\nabla\_\theta\log\pi\_\theta(a\mid s)] =0 } \\]

Or \\(P_t\\) est entièrement connu conditionnellement à \\(\mathcal H_t\\).

Donc, par la propriété de la tour :

\\[ \begin{aligned} \mathbb E[Z_tP_t] &=\mathbb E[ \mathbb E[Z_tP_t\mid\mathcal H_t]]\\\ &=\mathbb E[P_t\mathbb E[Z_t\mid\mathcal H_t]]\\\ &=0. \end{aligned} \\]

Nous pouvons donc retirer les récompenses passées.

### **6.2. Nouvel estimateur**

\\[ \boxed{ \nabla\_\theta J(\theta) = \mathbb E\_{\tau\sim p\_\theta} \left[ \sum\_{t=0}^{T-1} \gamma^tG_t \nabla\_\theta\log\pi\_\theta(a_t\mid s_t) \right] } \\]

C'est REINFORCE avec Reward-to-Go.

Le nouvel estimateur conserve le même biais nul et élimine des contributions inutiles. Il réduit généralement la variance, même si une réduction stricte de la variance de la somme entière n'est pas garantie pour tous les MDP.

**Convention importante pour la suite :** le facteur extérieur \\(\gamma^t\\) est nécessaire pour obtenir exactement le gradient de notre objectif actualisé initial. Dans les formulations pratiques de PPO, les transitions sont souvent pondérées uniformément et ce facteur n'apparaît pas explicitement. Nous distinguerons cette convention pratique de la formulation théorique.

## **7. Deuxième amélioration : introduction de la baseline**

Même avec le Reward-to-Go, nous rencontrons encore un problème.

Supposons deux actions équiprobables :

\\[ G(s,a_0)=100, \qquad G(s,a_1)=101. \\]

Les deux actions donnent des retours positifs.

Mais ce qui nous intéresse, ce n'est pas le fait qu'elles rapportent 100 ou 101. C'est le fait que la deuxième est légèrement meilleure.

La composante commune de 100 n'apporte aucune information permettant de choisir entre les deux actions.

### **7.1. L'idée mathématique**

Puisque nous savons que :

\\[ \mathbb E[Z_t\mid s_t]=0, \\]

pour toute fonction \\(b(s_t)\\) indépendante de l'action courante :

\\[ \mathbb E[b(s_t)Z_t]=0. \\]

Nous pouvons donc écrire :

\\[ \mathbb E[G_tZ_t] = \mathbb E[(G_t-b(s_t))Z_t]. \\]

D'où le nouvel estimateur :

\\[ \boxed{ \hat g_b= \sum_t\gamma^t (G_t-b(s_t)) \nabla\_\theta\log\pi\_\theta(a_t\mid s_t) } \\]

L'espérance est inchangée.

### **7.2. Pourquoi la variance diminue-t-elle ?**

Fixons un état \\(s\\), et considérons un paramètre scalaire.

Posons :

\\[ X=GZ,\qquad Y=Z. \\]

L'estimateur avec baseline est :

\\[ X_b=X-bY. \\]

Sa variance est :

\\[ \boxed{ \operatorname{Var}(X_b) = \operatorname{Var}(X) +b^2\operatorname{Var}(Y) -2b\operatorname{Cov}(X,Y) } \\]

Comme \\(\mathbb E[Y]=0\\), modifier \\(b\\) ne change pas l'espérance.

Mais modifier \\(b\\) change la variance grâce au terme de covariance.

C'est la méthode statistique des **Control Variates**.

Nous pouvons même chercher la meilleure baseline :

\\[ b^\*=\arg\min_b\operatorname{Var}(X_b). \\]

En dérivant :

\\[ 2b\operatorname{Var}(Y) -2\operatorname{Cov}(X,Y)=0. \\]

Donc :

\\[ b^\*= \frac{\operatorname{Cov}(X,Y)} {\operatorname{Var}(Y)}. \\]

En réintroduisant nos notations :

\\[ \boxed{ b^\*(s)= \frac{\mathbb E[GZ^2\mid s]} {\mathbb E[Z^2\mid s]} } \\]

Dans le cas vectoriel, si nous minimisons la trace de la covariance de cette contribution :

\\[ \boxed{ b^\*(s)= \frac{\mathbb E[G\\|Z\\|^2\mid s]} {\mathbb E[\\|Z\\|^2\mid s]} } \\]

Pour cette contribution individuelle, la réduction optimale vaut :

\\[ \operatorname{Var}(X\_{b^\*}) = \operatorname{Var}(X) - \frac{\operatorname{Cov}(X,Y)^2} {\operatorname{Var}(Y)}. \\]

Elle est donc nécessairement positive ou nulle, lorsque le dénominateur est non nul.

### **7.3. Exemple numérique interactif**

Reprenons les actions qui donnent des retours de 100 et 101.

Pour une politique de Bernoulli avec \\(p=0.5\\), les scores sont respectivement \\(-0.5\\) et \\(+0.5\\).

Ainsi :

\\[ \hat g= \begin{cases} -50 & a=a_0\\\ 50.5 & a=a_1. \end{cases} \\]

Le véritable gradient vaut pourtant seulement :

\\[ g=\frac{-50+50.5}{2}=0.25. \\]

Fais varier la baseline pour observer ce qui se passe.

Baseline b

# **0.0**

0

100.5

201

Gradient si a₀

## **-50.00**

Gradient si a₁

## **50.50**

Espérance

# **0.25**

Variance

# **2525.0625**

Sans baselineBaseline optimale

Nous passons d'une variance de \\(2525.0625\\) à une variance nulle dans cet exemple particulier.

Mais le véritable gradient reste exactement le même.

Une baseline mal choisie peut au contraire augmenter la variance. Il ne suffit donc pas d'introduire une baseline quelconque.

# **PARTIE II — Value Function, Advantage et Actor-Critic**

## **8. Comment choisir une baseline pertinente ?**

Nous venons de montrer que toute baseline indépendante de l'action peut être utilisée sans modifier l'espérance du gradient.

Mais quelle quantité représente naturellement le niveau de performance attendu dans un état ?

La **Value Function**.

\\[ \boxed{ V^\pi(s)=\mathbb E\_\pi[G_t\mid S_t=s] } \\]

Elle nous indique ce que nous pouvons espérer obtenir en moyenne à partir de l'état \\(s\\), en suivant la politique \\(\pi\\).

Introduisons également :

\\[ \boxed{ Q^\pi(s,a) = \mathbb E\_\pi[G_t\mid S_t=s,A_t=a] } \\]

et :

\\[ \boxed{ A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s) } \\]

Cette dernière quantité est l'**Advantage Function**.

Pour un horizon fini, ces fonctions peuvent également dépendre de l'instant \\(t\\). On peut inclure le temps restant dans la représentation de l'état pour conserver les notations \\(V(s)\\), \\(Q(s,a)\\) et \\(A(s,a)\\).

### **8.1. Différence fondamentale entre&#x20;**\\(V\\)**,&#x20;**\\(Q\\)**&#x20;et&#x20;**\\(A\\)

Nous avons :

\\[ V^\pi(s) = \mathbb E\_{a\sim\pi}[Q^\pi(s,a)]. \\]

Par conséquent :

\\[ \boxed{ \mathbb E\_{a\sim\pi}[A^\pi(s,a)]=0 } \\]

L'Advantage est centré autour de la performance moyenne de la politique dans cet état.

C'est précisément l'information dont nous avons besoin pour améliorer les décisions de l'agent.

Il faut toutefois distinguer cette baseline naturelle de la baseline optimale au sens de la variance. En général :

\\[ V^\pi(s)\neq b^\*(s). \\]

La Value Function constitue une approximation pratique et utile, mais n'est pas systématiquement la baseline de variance minimale.

## **9. Retrouver le Policy Gradient Theorem avec&#x20;**\\(Q\\)**&#x20;et&#x20;**\\(A\\)

Partons de :

\\[ \nabla\_\theta J(\theta) = \mathbb E\left[ \sum_t\gamma^tG_tZ_t \right]. \\]

En conditionnant par \\(s_t,a_t\\) :

\\[ \begin{aligned} \mathbb E[G_tZ_t\mid s_t,a_t] &=Z_t\mathbb E[G_t\mid s_t,a_t]\\\ &=Z_tQ^\pi(s_t,a_t). \end{aligned} \\]

D'où :

\\[ \boxed{ \nabla\_\theta J(\theta)= \mathbb E\_\pi\left[ \sum_t\gamma^t Q^\pi(s_t,a_t) \nabla\_\theta\log\pi\_\theta(a_t\mid s_t) \right] } \\]

Puisque \\(V^\pi(s_t)\\) est une baseline valide, nous obtenons aussi :

\\[ \boxed{ \nabla\_\theta J(\theta)= \mathbb E\_\pi\left[ \sum_t\gamma^t A^\pi(s_t,a_t) \nabla\_\theta\log\pi\_\theta(a_t\mid s_t) \right] } \\]

Nous avons donc quatre expressions différentes du même gradient :

| Poids associé au score \\(Z_t\\) | Propriété                        |
| -------------------------------- | -------------------------------- |
| Retour total \\(R(\tau)\\)       | REINFORCE initial                |
| \\(\gamma^tG_t\\)                | Respect de la causalité          |
| \\(\gamma^tQ^\pi(s_t,a_t)\\)     | Évaluation moyenne d'une action  |
| \\(\gamma^tA^\pi(s_t,a_t)\\)     | Évaluation relative d'une action |

Si nous connaissions exactement \\(Q^\pi\\) ou \\(A^\pi\\), nous n'aurions plus besoin de dépendre autant d'une réalisation particulière du futur.

Mais nous ne les connaissons pas.

C'est ce qui motive l'introduction du Critic.

## **10. Pourquoi REINFORCE avec baseline reste insuffisant**

Même si nous connaissons exactement \\(V^\pi(s_t)\\), notre estimateur pratique serait :

\\[ \hat A_t=G_t-V^\pi(s_t). \\]

Conditionnellement à l'état et à l'action :

\\[ \mathbb E[\hat A_t\mid s_t,a_t] =A^\pi(s_t,a_t). \\]

Mais :

\\[ \boxed{ \operatorname{Var}(\hat A_t\mid s_t,a_t) = \operatorname{Var}(G_t\mid s_t,a_t) } \\]

Pourquoi ? Parce que, pour un état fixé, \\(V^\pi(s_t)\\) est une constante.

La baseline peut réduire la variance du gradient dans son ensemble, mais elle ne supprime pas la variabilité des futurs possibles après une action fixée.

C'est une distinction essentielle.

Une bonne action peut recevoir un Advantage estimé négatif simplement parce que les actions suivantes ont été mauvaises.

C'est le **Temporal Credit Assignment Problem**.

Nous voulons apprendre à évaluer les états afin de ne plus être obligés d'attendre systématiquement la fin de la trajectoire pour juger une action.

## **11. Introduction d'Actor-Critic**

L'idée est de disposer de deux modèles.

L'Actor est paramétré par \\(\theta\\) :

\\[ \pi\_\theta(a\mid s). \\]

Le Critic est paramétré par \\(\phi\\) :

\\[ V\_\phi(s)\approx V^{\pi\_\theta}(s). \\]

Le Critic n'apprend pas nécessairement la valeur optimale \\(V^\*\\). Il essaie d'apprendre la valeur de la politique actuellement utilisée par l'Actor.

Il existe différentes familles d'Actor-Critic, dont certaines apprennent directement \\(Q^\pi(s,a)\\). Pour construire PPO, nous allons nous concentrer sur un Critic de type \\(V(s)\\).

## **12. Comment apprendre le Critic ? Approche Monte Carlo**

Nous cherchons à approximer :

\\[ V^\pi(s)=\mathbb E\_\pi[G_t\mid s_t=s]. \\]

Mais nous n'avons pas accès à cette espérance exacte.

Nous allons exploiter une propriété fondamentale de la régression quadratique.

### **12.1. Démonstration de la propriété de régression**

Soit :

\\[ m(X)=\mathbb E[Y\mid X]. \\]

Considérons une fonction quelconque \\(f(X)\\).

\\[ Y-f(X) = Y-m(X)+m(X)-f(X). \\]

En développant :

\\[ \begin{aligned} \mathbb E[(Y-f(X))^2] =&\mathbb E[(Y-m(X))^2]\\\ &+\mathbb E[(m(X)-f(X))^2]\\\ &+2\mathbb E[(Y-m(X))(m(X)-f(X))]. \end{aligned} \\]

Le dernier terme est nul car :

\\[ \mathbb E[Y-m(X)\mid X]=0. \\]

Nous obtenons donc :

\\[ \begin{aligned} \mathbb E[(Y-f(X))^2] =&\mathbb E[\operatorname{Var}(Y\mid X)]\\\ &+\mathbb E[(m(X)-f(X))^2]. \end{aligned} \\]

Le premier terme ne dépend pas de \\(f\\).

Le minimum est atteint lorsque :

\\[ \boxed{f^\*(X)=\mathbb E[Y\mid X]} \\]

Appliquons cette propriété au Reinforcement Learning :

\\[ X=S_t,\qquad Y=G_t. \\]

Nous obtenons :

\\[ \boxed{ V^\pi= \arg\min_f \mathbb E\_\pi[(f(S_t)-G_t)^2] } \\]

Il suffit donc d'entraîner un réseau de neurones sur les returns observés.

### **12.2. Construction des labels**

Imaginons une trajectoire avec \\(\gamma=1\\) :

Nous construisons le dataset :

\\[ \mathcal D= \\{(s_0,9),(s_1,7),(s_2,4),(s_3,5)\\}. \\]

Puis nous minimisons :

\\[ \boxed{ \mathcal L_V^{MC}(\phi) = \frac1M\sum\_{i=1}^{M} (V\_\phi(s_i)-G_i)^2 } \\]

C'est simplement une régression supervisée, avec des labels produits par interaction avec l'environnement.

Il n'est pas nécessaire de faire plusieurs rollouts à partir de chaque état exact. Le réseau généralise entre les états visités.

Cependant, cette généralisation dépend de la qualité des données, de la couverture de l'espace des états et de la capacité du réseau.

### **12.3. Problème de Monte Carlo**

Nous utilisons encore :

\\[ G_t=r_t+\gamma r\_{t+1}+\cdots. \\]

Nos labels sont donc potentiellement très bruités.

De plus, il faut connaître l'ensemble du futur de la trajectoire pour calculer \\(G_t\\) exactement.

Nous avons introduit un réseau de neurones pour estimer le futur, mais nous devons encore observer tout le futur pour entraîner ce réseau.

Peut-on faire autrement ?

Oui, grâce à l'équation de Bellman.

## **13. Temporal Difference Learning et Bootstrapping**

Partons de la définition :

\\[ V^\pi(s_t)=\mathbb E\_\pi[G_t\mid s_t]. \\]

Or :

\\[ G_t=r_t+\gamma G\_{t+1}. \\]

Par conséquent :

\\[ V^\pi(s_t) = \mathbb E\_\pi[r_t+\gamma G\_{t+1}\mid s_t]. \\]

Grâce à la propriété de Markov et à la tour des espérances :

\\[ \boxed{ V^\pi(s_t) = \mathbb E\_\pi[ r_t+\gamma V^\pi(s\_{t+1}) \mid s_t] } \\]

C'est l'équation de Bellman pour l'évaluation d'une politique.

Remarque que nous n'avons plus besoin d'observer toutes les futures récompenses si nous connaissons la valeur de l'état suivant.

Mais nous ne connaissons toujours pas \\(V^\pi\\).

Nous utilisons alors notre estimation actuelle :

\\[ V\_\phi(s\_{t+1}). \\]

La nouvelle target devient :

\\[ \boxed{ y_t^{TD}=r_t+\gamma V\_\phi(s\_{t+1}) } \\]

C'est le **Bootstrapping** : utiliser une estimation déjà disponible pour construire une nouvelle estimation.

### **13.1. Comparaison des targets**

**Monte Carlo**

\\[ y_t^{MC}=r_t+\gamma r\_{t+1}+\gamma^2r\_{t+2}+\cdots \\]

**Temporal Difference TD(0)**

\\[ y_t^{TD}=r_t+\gamma V\_\phi(s\_{t+1}) \\]

Nous n'avons plus besoin d'attendre la fin de l'épisode pour construire la target.

Une seule transition suffit :

\\[ (s_t,a_t,r_t,s\_{t+1}). \\]

### **13.2. La fonction de perte du Critic**

\\[ \boxed{ \mathcal L_V^{TD}(\phi) = \frac12 \left( V\_\phi(s_t)- \operatorname{sg}[r_t+\gamma V\_\phi(s\_{t+1})] \right)^2 } \\]

où \\(\operatorname{sg}\\) signifie *stop gradient*.

Définissons la **TD Error** :

\\[ \boxed{ \delta_t= r_t+\gamma V\_\phi(s\_{t+1})-V\_\phi(s_t) } \\]

Nous avons :

\\[ \nabla\_\phi\mathcal L_V^{TD} = -\delta_t\nabla\_\phi V\_\phi(s_t). \\]

La descente de gradient donne alors :

\\[ \boxed{ \phi\leftarrow \phi+\beta\delta_t\nabla\_\phi V\_\phi(s_t) } \\]

Il s'agit d'une *Semi-Gradient Method*, car nous ne dérivons pas la target par rapport à \\(\phi\\).

Sans le stop gradient, nous risquerions de modifier simultanément la prédiction actuelle et la prédiction qui sert de label.

### **13.3. Comment apprendre à partir d'estimations initialement fausses ?**

Considérons un environnement déterministe :

\\[ A\xrightarrow{r=0}B \xrightarrow{r=0}C \xrightarrow{r=10}\text{Terminal}. \\]

Avec :

\\[ \gamma=0.9. \\]

Les véritables valeurs sont :

\\[ V^\pi(A)=8.1,\quad V^\pi(B)=9,\quad V^\pi(C)=10. \\]

Initialisons toutes les estimations à zéro.

En utilisant TD(0) avec un learning rate égal à 1, les récompenses se propagent progressivement vers les états précédents.

## **Épisode 0**

&#x20;Reset

Toutes les estimations sont initialement nulles.

PrécédentÉpisode suivant&#x20;

Exemple tabulaire déterministe avec des mises à jour dans l'ordre A, B, C.

Dans un environnement stochastique, cette propagation est progressive et nécessite généralement plusieurs observations.

Pour une politique fixée, l'opérateur de Bellman :

\\[ (\mathcal T^\pi V)(s) = \mathbb E\_\pi[r+\gamma V(s')\mid s] \\]

possède, lorsque \\(\gamma<1\\), une propriété de contraction :

\\[ \\|\mathcal T^\pi V_1-\mathcal T^\pi V_2\\|\_\infty \leq \gamma\\|V_1-V_2\\|\_\infty. \\]

Son unique point fixe est \\(V^\pi\\).

C'est ce qui justifie théoriquement le principe de l'évaluation itérative d'une politique. En revanche, cela ne garantit pas automatiquement la convergence de TD avec n'importe quel réseau de neurones.

## **14. Monte Carlo vs TD : démonstration du compromis biais-variance**

Nous comparons deux targets permettant d'estimer \\(V^\pi(s_t)\\).

\\[ Y_t^{MC}=G_t \\]

et :

\\[ Y_t^{TD}=r_t+\gamma V\_\phi(s\_{t+1}). \\]

### **14.1. Biais de Monte Carlo**

Par définition :

\\[ \mathbb E[G_t\mid s_t]=V^\pi(s_t). \\]

Donc :

\\[ \boxed{ \operatorname{Bias}(Y_t^{MC}\mid s_t)=0 } \\]

### **14.2. Biais de TD**

Posons :

\\[ V\_\phi(s)=V^\pi(s)+e\_\phi(s), \\]

où \\(e\_\phi\\) représente l'erreur d'approximation du Critic.

Alors :

\\[ \begin{aligned} \mathbb E[Y_t^{TD}\mid s_t] =&\mathbb E[r_t+\gamma V^\pi(s\_{t+1})\mid s_t]\\\ &+\gamma\mathbb E[e\_\phi(s\_{t+1})\mid s_t]. \end{aligned} \\]

En utilisant Bellman :

\\[ \boxed{ \operatorname{Bias}(Y_t^{TD}\mid s_t) = \gamma\mathbb E[e\_\phi(s\_{t+1})\mid s_t] } \\]

Si le Critic est exact, la target TD est sans biais.

Mais si ses prédictions sont imparfaites, il peut transmettre ses propres erreurs aux nouvelles targets.

### **14.3. Pourquoi TD peut-il avoir une variance plus faible ?**

Supposons temporairement que le Critic soit parfait.

Nous savons que :

\\[ G_t=r_t+\gamma G\_{t+1}. \\]

Conditionnons par la première transition :

\\[ \begin{aligned} \mathbb E[G_t\mid s_t,a_t,r_t,s\_{t+1}] &=r_t+\gamma V^\pi(s\_{t+1})\\\ &=Y_t^{TD}. \end{aligned} \\]

La target TD est donc une espérance conditionnelle de la target Monte Carlo.

Par la loi de la variance totale :

\\[ \begin{aligned} \operatorname{Var}(G_t\mid s_t) =&\operatorname{Var}(Y_t^{TD}\mid s_t)\\\ &+\gamma^2\mathbb E[ \operatorname{Var}(G\_{t+1}\mid s\_{t+1}) \mid s_t]. \end{aligned} \\]

Donc :

\\[ \boxed{ \operatorname{Var}(Y_t^{TD}\mid s_t) \leq \operatorname{Var}(Y_t^{MC}\mid s_t) } \\]

Cette réduction de variance est liée au principe de **Rao-Blackwellisation** : remplacer une variable aléatoire par son espérance conditionnelle supprime une partie de sa variabilité.

Lorsque le Critic est approximatif, la réduction de variance n'est plus systématiquement garantie, mais elle constitue l'intuition centrale du Bootstrapping.

**Monte Carlo**

Sans biais, mais futur entièrement aléatoire.

**TD avec Critic approximatif**

Variance potentiellement réduite, mais biais possible.

Distributions illustratives, et non résultats d'une expérience réelle.

## **15. Utiliser la TD Error pour entraîner l'Actor**

Jusqu'ici, la TD Error servait à entraîner le Critic :

\\[ \delta_t=r_t+\gamma V\_\phi(s\_{t+1})-V\_\phi(s_t). \\]

Mais elle possède une deuxième interprétation extrêmement importante.

Rappelons :

\\[ A^\pi(s_t,a_t) = Q^\pi(s_t,a_t)-V^\pi(s_t). \\]

Or l'équation de Bellman pour \\(Q^\pi\\) donne :

\\[ Q^\pi(s_t,a_t) = \mathbb E[ r_t+\gamma V^\pi(s\_{t+1}) \mid s_t,a_t]. \\]

Ainsi :

\\[ A^\pi(s_t,a_t) = \mathbb E[ r_t+\gamma V^\pi(s\_{t+1})-V^\pi(s_t) \mid s_t,a_t]. \\]

Donc, si le Critic est parfait :

\\[ \boxed{ \mathbb E[\delta_t\mid s_t,a_t] = A^\pi(s_t,a_t) } \\]

La TD Error est un estimateur de l'Advantage.

Nous venons ainsi de trouver une quantité qui permet d'entraîner simultanément les deux réseaux.

**Mise à jour du Critic :**

\\[ \boxed{ \phi\leftarrow \phi+\beta\delta_t\nabla\_\phi V\_\phi(s_t) } \\]

**Mise à jour de l'Actor :**

\\[ \boxed{ \theta\leftarrow \theta+\alpha\gamma^t\delta_t \nabla\_\theta\log\pi\_\theta(a_t\mid s_t) } \\]

L'Actor maximise la probabilité des actions dont la TD Error est positive, et minimise celle des actions dont la TD Error est négative, toutes choses égales par ailleurs.

### **15.1. Cycle complet d'Actor-Critic**

### **15.2. Nouveau problème : un Critic imparfait peut tromper l'Actor**

Supposons :

\\[ V\_\phi(s)=V^\pi(s)+e(s). \\]

Alors :

\\[ \delta_t^\phi = \delta_t^\pi+ \gamma e(s\_{t+1})-e(s_t). \\]

Conditionnellement à l'état et à l'action :

\\[ \boxed{ \mathbb E[\delta_t^\phi\mid s_t,a_t] = A^\pi(s_t,a_t) +\gamma\mathbb E[e(s\_{t+1})\mid s_t,a_t] -e(s_t) } \\]

Le Critic peut donc produire un Advantage biaisé.

Il existe une subtilité intéressante : dans le gradient de l'Actor, le terme \\(-e(s_t)\\) se comporte comme une baseline et disparaît en espérance. En revanche, l'erreur portant sur l'état suivant peut dépendre de l'action et introduire un véritable biais dans le policy gradient.

Nous avons remplacé une partie du problème de variance par un problème potentiel de biais.

D'où une nouvelle question :

**Pouvons-nous trouver un compromis entre Monte Carlo et TD(0), plutôt que de choisir exclusivement l'un des deux ?**

C'est exactement l'idée de GAE.

# **PARTIE III — Generalized Advantage Estimation (GAE)**

## **16. Passer de TD(0) à N-step TD**

Nous disposons actuellement de deux façons d'estimer l'Advantage.

Monte Carlo :

\\[ \hat A_t^{MC} = G_t-V\_\phi(s_t). \\]

TD(0) :

\\[ \hat A_t^{(1)} = r_t+\gamma V\_\phi(s\_{t+1})-V\_\phi(s_t). \\]

Dans le premier cas, nous observons tout le futur. Dans le second, nous observons seulement une transition et nous estimons le reste.

Pourquoi ne pas observer deux transitions ?

\\[ \hat A_t^{(2)} = r_t+\gamma r\_{t+1} +\gamma^2V\_\phi(s\_{t+2}) -V\_\phi(s_t). \\]

Ou trois transitions ?

\\[ \hat A_t^{(3)} = r_t+\gamma r\_{t+1}+\gamma^2r\_{t+2} +\gamma^3V\_\phi(s\_{t+3}) -V\_\phi(s_t). \\]

Nous pouvons généraliser :

\\[ \boxed{ \hat A_t^{(n)} = \sum\_{l=0}^{n-1}\gamma^lr\_{t+l} +\gamma^nV\_\phi(s\_{t+n}) -V\_\phi(s_t) } \\]

C'est l'estimation de l'Advantage avec un retour N-step.

Nombre de transitions observées

## **3**

TD(0)

5-step TD

MC

Récompenses observées : 3

Récompenses estimées par le Critic : 7

\\[ \hat A_t^{(3)}=\sum\_{l=0}^{2}\gamma^lr\_{t+l}+\gamma^{3}V\_\phi(s\_{t+3})-V\_\phi(s_t) \\]

Exemple d'un épisode comportant dix transitions avant l'état terminal.

Plus \\(n\\) est grand, plus nous dépendons des récompenses réellement observées.

Plus \\(n\\) est petit, plus nous faisons confiance au Critic.

Cependant, quel \\(n\\) devons-nous choisir ?

## **17. Réécrire les N-step Advantages avec les TD Errors**

Définissons :

\\[ \delta_t=r_t+\gamma V\_\phi(s\_{t+1})-V\_\phi(s_t). \\]

Nous avons immédiatement :

\\[ \hat A_t^{(1)}=\delta_t. \\]

Considérons maintenant :

\\[ \delta_t+\gamma\delta\_{t+1}. \\]

En développant :

\\[ \begin{aligned} \delta_t+\gamma\delta\_{t+1} =&r_t+\gamma V\_\phi(s\_{t+1}) -V\_\phi(s_t)\\\ &+\gamma r\_{t+1} +\gamma^2V\_\phi(s\_{t+2})\\\ &-\gamma V\_\phi(s\_{t+1}). \end{aligned} \\]

Les termes intermédiaires s'annulent.

Il reste :

\\[ \delta_t+\gamma\delta\_{t+1} = r_t+\gamma r\_{t+1} +\gamma^2V\_\phi(s\_{t+2}) -V\_\phi(s_t). \\]

Donc :

\\[ \hat A_t^{(2)} = \delta_t+\gamma\delta\_{t+1}. \\]

De la même manière :

\\[ \hat A_t^{(3)} = \delta_t+\gamma\delta\_{t+1} +\gamma^2\delta\_{t+2}. \\]

Et finalement :

\\[ \boxed{ \hat A_t^{(n)} = \sum\_{l=0}^{n-1}\gamma^l\delta\_{t+l} } \\]

Nous venons de transformer le problème.

Au lieu de manipuler directement les récompenses et les valeurs, nous pouvons construire n'importe quel N-step Advantage à partir d'une somme de TD Errors.

## **18. L'idée fondamentale de GAE**

Au lieu de choisir un seul horizon \\(n\\), nous allons faire une moyenne pondérée des différentes estimations.

Nous introduisons un paramètre :

\\[ \lambda\in[0,1]. \\]

Et définissons, pour un horizon infini :

\\[ \boxed{ \hat A_t^{GAE} = (1-\lambda) \sum\_{n=1}^{\infty} \lambda^{n-1}\hat A_t^{(n)} } \\]

Pour \\(\lambda<1\\), les poids forment une distribution :

\\[ (1-\lambda)\sum\_{n=1}^{\infty}\lambda^{n-1}=1. \\]

GAE consiste donc à combiner plusieurs estimations de l'Advantage, avec des horizons différents. Cette méthode a été introduite dans les travaux de Schulman et al. sur le compromis biais-variance du Policy Gradient.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv+1



### **18.1. Démonstration de la formule finale**

Remplaçons les N-step Advantages par leurs expressions :

\\[ \begin{aligned} \hat A_t^{GAE} =(1-\lambda)\big[ &\delta_t\\\ &+\lambda(\delta_t+\gamma\delta\_{t+1})\\\ &+\lambda^2(\delta_t+\gamma\delta\_{t+1} +\gamma^2\delta\_{t+2})\\\ &+\cdots\big]. \end{aligned} \\]

Regroupons les termes associés à chaque TD Error.

Pour \\(\delta_t\\) :

\\[ (1-\lambda)\sum\_{n=0}^{\infty}\lambda^n=1. \\]

Pour \\(\delta\_{t+1}\\) :

\\[ (1-\lambda)\gamma \sum\_{n=1}^{\infty}\lambda^n = \gamma\lambda. \\]

Pour \\(\delta\_{t+2}\\) :

\\[ (1-\lambda)\gamma^2 \sum\_{n=2}^{\infty}\lambda^n = \gamma^2\lambda^2. \\]

Nous obtenons donc :

\\[ \boxed{ \hat A_t^{GAE(\gamma,\lambda)} = \sum\_{l=0}^{\infty} (\gamma\lambda)^l\delta\_{t+l} } \\]

C'est la formule classique de GAE.

Dans une trajectoire finie comportant encore \\(L\\) transitions, la somme est tronquée après \\(L\\) TD Errors. La formulation équivalente comme moyenne des N-step Advantages attribue alors le poids résiduel \\(\lambda^{L-1}\\) au dernier horizon \\(L\\).

### **18.2. Comment interpréter&#x20;**\\(\lambda\\)**&#x20;?**

Paramètre λ

# **0.95**

TD(0)

0.5

Monte Carlo

Discount factor γ

**0.99**

Coefficient de chaque TD Error future : (γλ)ˡ.

\\[ \hat A_t=\delta_t+0.941\delta\_{t+1}+0.885\delta\_{t+2}+\cdots \\]

Les informations futures interviennent avec des poids décroissants.

Lorsque \\(\lambda=0\\) :

\\[ \hat A_t^{GAE}=\delta_t. \\]

Lorsque \\(\lambda=1\\) :

\\[ \hat A_t^{GAE}= \sum_l\gamma^l\delta\_{t+l}. \\]

Par télescopage des valeurs intermédiaires, pour un épisode terminé :

\\[ \hat A_t^{GAE}=G_t-V\_\phi(s_t). \\]

GAE réalise donc une interpolation entre les deux approches.

| Paramètre          | Biais lié au Bootstrapping            | Variance typique |
| ------------------ | ------------------------------------- | ---------------- |
| \\(\lambda=0\\)    | Plus important si Critic imparfait    | Faible           |
| \\(\lambda=0.5\\)  | Intermédiaire                         | Intermédiaire    |
| \\(\lambda=0.95\\) | Généralement réduit                   | Plus importante  |
| \\(\lambda=1\\)    | Pas de Bootstrapping en fin d'épisode | Élevée           |

Ces tendances ne constituent pas une monotonie universelle du biais et de la variance.

En particulier, même pour \\(\lambda=1\\), l'Advantage estimé peut être conditionnellement biaisé si la baseline \\(V\_\phi(s)\\) est imparfaite. Cependant, cette erreur de baseline ne biaise pas le policy gradient en espérance lorsqu'elle est indépendante de l'action.

## **19. Calculer GAE efficacement**

Nous avons :

\\[ \hat A_t^{GAE} = \delta_t+ \gamma\lambda\delta\_{t+1} +(\gamma\lambda)^2\delta\_{t+2} +\cdots. \\]

Nous pouvons donc écrire :

\\[ \boxed{ \hat A_t^{GAE} = \delta_t+\gamma\lambda\hat A\_{t+1}^{GAE} } \\]

C'est une formule récursive.

Il suffit de parcourir la trajectoire à l'envers.

Prenons un exemple :

| Instant  | Récompense \\(r_t\\) | Valeur \\(V\_\phi(s_t)\\) |
| -------- | -------------------- | ------------------------- |
| 0        | 1                    | 4                         |
| 1        | 2                    | 3                         |
| 2        | 4                    | 2                         |
| Terminal | —                    | 0                         |

Avec :

\\[ \gamma=0.9,\qquad\lambda=0.8. \\]

Les TD Errors sont :

\\[ \begin{aligned} \delta_0&=1+0.9(3)-4=-0.3\\\ \delta_1&=2+0.9(2)-3=0.8\\\ \delta_2&=4+0-2=2. \end{aligned} \\]

Puis, en remontant la trajectoire :

\\[ \begin{aligned} \hat A_2&=2\\\ \hat A_1&=0.8+0.72(2)=2.24\\\ \hat A_0&=-0.3+0.72(2.24)=1.3128. \end{aligned} \\]

Observe un résultat intéressant :

\\[ \delta_0=-0.3 \\]

mais :

\\[ \hat A_0^{GAE}=1.3128>0. \\]

TD(0) aurait découragé l'action initiale.

GAE utilise également les informations apportées par les transitions suivantes, ce qui permet ici de corriger cette évaluation.

### **19.1. Les targets du Critic**

Puisque :

\\[ A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s), \\]

nous pouvons reconstruire un retour estimé à partir de GAE :

\\[ \boxed{ \hat R_t^\lambda= \hat A_t^{GAE}+V\_{\phi\_{\text{old}}}(s_t) } \\]

Dans notre exemple :

| Instant | Advantage GAE | Ancienne valeur | Value target |
| ------- | ------------- | --------------- | ------------ |
| 0       | 1.3128        | 4               | 5.3128       |
| 1       | 2.24          | 3               | 5.24         |
| 2       | 2             | 2               | 4            |

Nous pouvons maintenant entraîner :

- L'Actor avec les Advantages.
- Le Critic avec les value targets.

Nous avons donc résolu une grande partie du problème d'estimation du gradient.

Mais nous n'avons toujours pas résolu un autre problème fondamental : la manière dont nous optimisons la politique à partir des données collectées.

C'est ce qui va nous conduire à PPO.

# **PARTIE IV — Le problème de l'optimisation On-Policy**

## **20. Pourquoi ne pas effectuer plusieurs epochs ?**

Supposons que nous disposions maintenant d'un Actor-Critic utilisant GAE.

Nous collectons 2 048 transitions avec notre politique actuelle.

\\[ \mathcal D= \\{(s_i,a_i,r_i,\hat A_i)\\}\_{i=1}^{2048}. \\]

Nous calculons la fonction de perte :

\\[ \mathcal L\_{PG}(\theta) = -\frac1M\sum_i \log\pi\_\theta(a_i\mid s_i)\hat A_i. \\]

Puis nous effectuons une mise à jour.

Une idée naturelle serait de réutiliser le même dataset, exactement comme dans le Supervised Learning, afin d'effectuer plusieurs epochs.

Pourquoi cela pose-t-il problème ?

### **20.1. La distribution change**

Le gradient théorique est :

\\[ g(\theta) = \mathbb E\_{\tau\sim p\_\theta} [f\_\theta(\tau)]. \\]

À l'instant de la collecte, nous avons :

\\[ \tau_i\sim p\_{\theta\_{\text{old}}}. \\]

Après une première mise à jour :

\\[ \theta_1\neq\theta\_{\text{old}}. \\]

Le gradient que nous voulons calculer est désormais :

\\[ g(\theta_1) = \mathbb E\_{\tau\sim p\_{\theta_1}} [f\_{\theta_1}(\tau)]. \\]

Mais les trajectoires disponibles proviennent toujours de :

\\[ p\_{\theta\_{\text{old}}}. \\]

En général :

\\[ \boxed{ \mathbb E\_{p\_{\theta\_{\text{old}}}} [f\_{\theta_1}(\tau)] \neq \mathbb E\_{p\_{\theta_1}} [f\_{\theta_1}(\tau)] } \\]

C'est un **Distribution Mismatch**.

Nous aimerions pourtant réutiliser ces trajectoires, car les interactions avec l'environnement sont coûteuses.

Pour cela, nous allons utiliser l'Importance Sampling.

## **21. Importance Sampling**

Commençons par le problème statistique général.

Nous cherchons à estimer :

\\[ I=\mathbb E\_{X\sim p}[f(X)]. \\]

Mais nous disposons uniquement d'échantillons :

\\[ X_i\sim q. \\]

Nous pouvons écrire :

\\[ \begin{aligned} I &=\int p(x)f(x)dx\\\ &=\int q(x)\frac{p(x)}{q(x)}f(x)dx\\\ &=\mathbb E\_{X\sim q} \left[ \frac{p(X)}{q(X)}f(X) \right]. \end{aligned} \\]

D'où :

\\[ \boxed{ \mathbb E_p[f(X)] = \mathbb E_q[w(X)f(X)] } \\]

avec :

\\[ w(X)=\frac{p(X)}{q(X)}. \\]

Il faut naturellement que \\(q\\) couvre le support nécessaire de \\(p\\).

### **21.1. Exemple numérique**

Supposons deux actions \\(a_1\\) et \\(a_2\\).

L'ancienne politique est :

\\[ \pi\_{\text{old}}=(0.8,0.2). \\]

La nouvelle politique est :

\\[ \pi\_{\text{new}}=(0.4,0.6). \\]

Et une fonction d'évaluation :

\\[ f(a_1)=2,\qquad f(a_2)=10. \\]

Nous voulons calculer :

\\[ \mathbb E\_{\pi\_{\text{new}}}[f(a)] = 0.4(2)+0.6(10)=6.8. \\]

Mais si nous utilisons directement les anciennes données :

\\[ \mathbb E\_{\pi\_{\text{old}}}[f(a)] = 0.8(2)+0.2(10)=3.6. \\]

L'estimation est incorrecte.

Appliquons l'Importance Sampling.

| Action    | Ancienne probabilité | Nouvelle probabilité | Poids d'importance |
| --------- | -------------------- | -------------------- | ------------------ |
| \\(a_1\\) | 0.8                  | 0.4                  | 0.5                |
| \\(a_2\\) | 0.2                  | 0.6                  | 3                  |

Nous obtenons :

\\[ \begin{aligned} \mathbb E\_{\pi\_{\text{old}}}[wf] &=0.8(0.5)(2)+0.2(3)(10)\\\ &=0.8+6\\\ &=6.8. \end{aligned} \\]

Nous avons retrouvé exactement l'espérance sous la nouvelle distribution.

L'action \\(a_2\\) était sous-représentée dans les anciennes données. Nous compensons en lui donnant un poids supérieur.

## **22. Application aux trajectoires de RL**

Nous voulons calculer :

\\[ \nabla\_\theta J(\theta) = \mathbb E\_{\tau\sim p\_\theta} \left[ R(\tau)\nabla\_\theta\log p\_\theta(\tau) \right]. \\]

Appliquons directement l'Importance Sampling :

\\[ \boxed{ \nabla\_\theta J(\theta) = \mathbb E\_{\tau\sim p\_{\text{old}}} \left[ \frac{p\_\theta(\tau)}{p\_{\text{old}}(\tau)} R(\tau) \nabla\_\theta\log p\_\theta(\tau) \right] } \\]

C'est une correction exacte au niveau de la trajectoire, sous les hypothèses de support et de régularité.

Calculons le rapport :

\\[ \frac{p\_\theta(\tau)}{p\_{\text{old}}(\tau)} = \frac{ \mu_0(s_0) \prod_t\pi\_\theta(a_t\mid s_t)P(s\_{t+1}\mid s_t,a_t) }{ \mu_0(s_0) \prod_t\pi\_{\text{old}}(a_t\mid s_t)P(s\_{t+1}\mid s_t,a_t) }. \\]

Les probabilités de transition se simplifient.

Donc :

\\[ \boxed{ w(\tau)= \prod\_{t=0}^{T-1} \frac{\pi\_\theta(a_t\mid s_t)} {\pi\_{\text{old}}(a_t\mid s_t)} } \\]

Posons :

\\[ \rho_t(\theta)= \frac{\pi\_\theta(a_t\mid s_t)} {\pi\_{\text{old}}(a_t\mid s_t)}. \\]

Alors :

\\[ w(\tau)=\prod_t\rho_t(\theta). \\]

### **22.1. Nouveau problème : explosion des poids d'importance**

Supposons que chaque ratio soit seulement égal à 1.1 le long d'une trajectoire.

Nous avons :

\\[ w(\tau)=1.1^T. \\]

04K8K12K16K0102030405060708090100

Pour 100 transitions, le poids de cette trajectoire devient supérieur à 13 000.

À l'inverse :

\\[ 0.9^{100}\approx0.00002656. \\]

Certaines trajectoires peuvent donc recevoir des poids gigantesques, tandis que d'autres deviennent pratiquement inutiles.

L'Importance Sampling exact peut introduire une variance extrêmement élevée.

Nous avons besoin d'une approximation plus exploitable.

**C'est à ce moment que nous devons réellement comprendre le Surrogate Objective de PPO.**

# **PARTIE V — Construction du Surrogate Objective**

## **23. Performance Difference Lemma**

Il existe un résultat fondamental permettant de comparer les performances de deux politiques.

Considérons :

\\[ \pi=\pi\_{\text{old}} \\]

et :

\\[ \pi'=\pi\_{\text{new}}. \\]

Pour simplifier les démonstrations qui suivent, nous passons à un horizon infini avec \\(0\leq\gamma<1\\), les épisodes terminés pouvant être représentés par un état absorbant de valeur nulle.

Nous voulons savoir :

\\[ J(\pi')-J(\pi). \\]

Au lieu de comparer directement les returns des deux politiques, nous allons utiliser l'Advantage de l'ancienne politique.

### **23.1. Démonstration**

Rappelons que :

\\[ A^\pi(s_t,a_t) = \mathbb E[ r_t+\gamma V^\pi(s\_{t+1})-V^\pi(s_t) \mid s_t,a_t]. \\]

Considérons maintenant des trajectoires générées par la nouvelle politique \\(\pi'\\).

Nous avons :

\\[ \begin{aligned} &\mathbb E\_{\tau\sim\pi'} \left[ \sum\_{t=0}^{\infty}\gamma^tA^\pi(s_t,a_t) \right]\\\ &=\mathbb E\_{\tau\sim\pi'} \left[ \sum\_{t=0}^{\infty}\gamma^t (r_t+\gamma V^\pi(s\_{t+1})-V^\pi(s_t)) \right]. \end{aligned} \\]

Développons les premiers termes :

\\[ \begin{aligned} &r_0+\gamma V^\pi(s_1)-V^\pi(s_0)\\\ &+\gamma r_1+\gamma^2V^\pi(s_2)-\gamma V^\pi(s_1)\\\ &+\gamma^2r_2+\gamma^3V^\pi(s_3)-\gamma^2V^\pi(s_2)\\\ &+\cdots \end{aligned} \\]

Les valeurs intermédiaires s'annulent.

Il reste :

\\[ \sum\_{t=0}^{\infty}\gamma^tr_t - V^\pi(s_0). \\]

En prenant l'espérance :

\\[ \mathbb E\_{\tau\sim\pi'} \left[\sum_t\gamma^tr_t\right] - \mathbb E\_{s_0\sim\mu_0}[V^\pi(s_0)]. \\]

Le premier terme est \\(J(\pi')\\).

Le second est \\(J(\pi)\\).

Nous obtenons donc :

\\[ \boxed{ J(\pi')-J(\pi) = \mathbb E\_{\tau\sim\pi'} \left[ \sum\_{t=0}^{\infty}\gamma^tA^\pi(s_t,a_t) \right] } \\]

C'est le **Performance Difference Lemma**.

### **23.2. Interprétation**

Pour déterminer à quel point une nouvelle politique est meilleure que l'ancienne, nous pouvons évaluer les actions de la nouvelle politique à l'aide des Advantages de l'ancienne politique.

C'est un résultat remarquable.

Nous n'avons pas nécessairement besoin de recalculer immédiatement :

\\[ V^{\pi'},\quad Q^{\pi'},\quad A^{\pi'}. \\]

Nous pouvons utiliser :

\\[ A^\pi. \\]

Cette propriété justifie le fait de conserver les Advantages de l'ancienne politique pendant plusieurs mises à jour.

Mais il reste une difficulté : l'espérance est toujours prise par rapport aux trajectoires de la nouvelle politique.

## **24. La distribution d'occupation des états**

Introduisons la distribution d'occupation actualisée :

\\[ \boxed{ d^\pi(s)= (1-\gamma) \sum\_{t=0}^{\infty} \gamma^tP\_\pi(S_t=s) } \\]

Elle représente la fréquence actualisée avec laquelle une politique visite chaque état.

Elle est normalisée :

\\[ \sum_s d^\pi(s)=1. \\]

Nous pouvons alors réécrire le Performance Difference Lemma :

\\[ \boxed{ J(\pi')-J(\pi) = \frac1{1-\gamma} \mathbb E\_{\substack{ s\sim d^{\pi'}\\\ a\sim\pi'(\cdot\mid s) }} [A^\pi(s,a)] } \\]

Deux distributions apparaissent :

\\[ \underbrace{d^{\pi'}(s)}\_{\text{Distribution des états}} \\]

et :

\\[ \underbrace{\pi'(a\mid s)}\_{\text{Distribution des actions}}. \\]

C'est extrêmement important de distinguer les deux.

### **24.1. Pourquoi la distribution des états pose-t-elle problème ?**

Imaginons un agent qui se trouve dans un labyrinthe.

**Ancienne politique**

Distribution des états dᵖⁱ

**Nouvelle politique**

Distribution des états dᵖⁱ′

En modifiant les probabilités des actions, nous modifions aussi les états que l'agent va rencontrer.

Nous pouvons facilement recalculer :

\\[ \pi'(a\mid s) \\]

pour un ancien état \\(s\\).

Mais nous ne pouvons généralement pas calculer directement :

\\[ d^{\pi'}(s) \\]

sans interagir à nouveau avec l'environnement ou connaître sa dynamique.

## **25. L'approximation centrale : garder la distribution des états fixe**

Supposons que la nouvelle politique reste proche de l'ancienne.

Nous effectuons l'approximation :

\\[ \boxed{ d^{\pi'}(s)\approx d^\pi(s) } \\]

Nous avons alors :

\\[ J(\pi')-J(\pi) \approx \frac1{1-\gamma} \mathbb E\_{\substack{s\sim d^\pi\\\a\sim\pi'}} [A^\pi(s,a)]. \\]

Maintenant, nous pouvons appliquer l'Importance Sampling uniquement sur les actions :

\\[ \begin{aligned} &\mathbb E\_{a\sim\pi'(\cdot\mid s)} [A^\pi(s,a)]\\\ &=\mathbb E\_{a\sim\pi(\cdot\mid s)} \left[ \frac{\pi'(a\mid s)}{\pi(a\mid s)} A^\pi(s,a) \right]. \end{aligned} \\]

En substituant :

\\[ \boxed{ J(\pi')-J(\pi) \approx \frac1{1-\gamma} \mathbb E\_{\substack{s\sim d^\pi\\\a\sim\pi}} \left[ \frac{\pi'(a\mid s)}{\pi(a\mid s)} A^\pi(s,a) \right] } \\]

En supprimant le facteur constant \\(1/(1-\gamma)\\), nous obtenons la fonction que nous allons maximiser :

\\[ \boxed{ L^{CPI}(\theta) = \mathbb E\_{\text{old}} \left[ \frac{\pi\_\theta(a_t\mid s_t)} {\pi\_{\text{old}}(a_t\mid s_t)} A^{\pi\_{\text{old}}}(s_t,a_t) \right] } \\]

CPI signifie *Conservative Policy Iteration*.

Cette fonction est appelée **Surrogate Objective** : une fonction objectif de substitution.

Elle n'est pas égale à la véritable performance \\(J(\theta)\\). Elle constitue une approximation locale de son amélioration.

#### **Ce que nous avons réellement fait**

\\[ \mathbb E\_{s\sim d^{\pi'},\ a\sim\pi'}[A^\pi] \\]

Approximation de la distribution des états

\\[ \mathbb E\_{s\sim d^\pi,\ a\sim\pi'}[A^\pi] \\]

Importance Sampling exact sur les actions

\\[ \mathbb E\_{s\sim d^\pi,\ a\sim\pi}\left[\frac{\pi'(a|s)}{\pi(a|s)}A^\pi\right] \\]

Estimation à partir des anciennes expériences

\\[ \frac1M\sum\_{i=1}^M\rho_i(\theta)\hat A_i \\]

Voilà pourquoi PPO utilise un ratio par action, et non le produit des ratios sur la trajectoire entière.

Ce n'est pas simplement une simplification arbitraire de l'Importance Sampling. Cela provient d'une approximation de la distribution d'occupation des états.

## **26. Montrer que le Surrogate Objective retrouve le Policy Gradient**

Définissons :

\\[ \rho_t(\theta) = \frac{\pi\_\theta(a_t\mid s_t)} {\pi\_{\text{old}}(a_t\mid s_t)}. \\]

Notre objectif devient :

\\[ L^{CPI}(\theta)= \mathbb E\_{\text{old}}[\rho_t(\theta)\hat A_t]. \\]

Calculons son gradient.

Les anciennes probabilités et les Advantages sont fixés.

\\[ \nabla\_\theta L^{CPI}(\theta) = \mathbb E\_{\text{old}} [\hat A_t\nabla\_\theta\rho_t(\theta)]. \\]

Or :

\\[ \begin{aligned} \nabla\_\theta\rho_t(\theta) &=\frac{\nabla\_\theta\pi\_\theta(a_t\mid s_t)} {\pi\_{\text{old}}(a_t\mid s_t)}\\\ &=\frac{ \pi\_\theta(a_t\mid s_t) \nabla\_\theta\log\pi\_\theta(a_t\mid s_t) }{ \pi\_{\text{old}}(a_t\mid s_t) }\\\ &=\rho_t(\theta) \nabla\_\theta\log\pi\_\theta(a_t\mid s_t). \end{aligned} \\]

Finalement :

\\[ \boxed{ \nabla\_\theta L^{CPI}(\theta) = \mathbb E\_{\text{old}} \left[ \rho_t(\theta)\hat A_t \nabla\_\theta\log\pi\_\theta(a_t\mid s_t) \right] } \\]

À l'instant de la collecte :

\\[ \theta=\theta\_{\text{old}}. \\]

Donc :

\\[ \rho_t(\theta\_{\text{old}})=1. \\]

Nous obtenons :

\\[ \boxed{ \left.\nabla\_\theta L^{CPI}(\theta)\right|\_{\theta\_{\text{old}}} = \mathbb E\_{\text{old}} [ \hat A_t \nabla\_\theta\log\pi\_\theta(a_t\mid s_t) ] } \\]

C'est exactement le même estimateur que le Vanilla Policy Gradient au point de collecte.

Avec les Advantages exacts et la distribution d'occupation actualisée, ce gradient correspond au véritable policy gradient à un facteur constant près.

Nous avons donc construit une fonction qui possède deux propriétés intéressantes : elle est localement cohérente avec le Policy Gradient et peut être optimisée à partir d'un batch d'anciennes expériences.

Mais il y a encore un problème.

L'approximation :

\\[ d^{\pi\_\theta}\approx d^{\pi\_{\text{old}}} \\]

n'est valide que si nous ne nous éloignons pas trop de l'ancienne politique.

Nous devons donc contrôler l'amplitude du changement de politique.

# **PARTIE VI — Trust Region Policy Optimization (TRPO)**

## **27. Pourquoi maximiser directement le Surrogate Objective est dangereux**

Notre nouvel objectif est :

\\[ L^{CPI}(\theta) = \mathbb E\_{\text{old}} [\rho_t(\theta)\hat A_t]. \\]

Considérons une transition individuelle.

### **Si l'Advantage est positif**

\\[ \hat A_t>0. \\]

Nous voulons maximiser :

\\[ \rho_t(\theta)\hat A_t. \\]

L'objectif encourage donc l'augmentation de la probabilité de cette action.

### **Si l'Advantage est négatif**

\\[ \hat A_t<0. \\]

L'objectif encourage la diminution de sa probabilité.

**Advantage positif**

Augmenter la probabilité améliore continuellement l'objectif.

**Advantage négatif**

Diminuer la probabilité améliore continuellement l'objectif.

Mais l'Advantage que nous utilisons est une estimation.

Une action peut recevoir un Advantage positif en raison d'une trajectoire particulièrement chanceuse.

Si nous optimisons trop longtemps sur les mêmes données, nous risquons d'augmenter excessivement la probabilité de cette action.

Nous pouvons ainsi obtenir une nouvelle politique qui maximise très bien le Surrogate Objective, mais qui est beaucoup moins performante dans l'environnement.

Illustration conceptuelle : les deux objectifs coïncident localement, mais peuvent diverger lorsque la politique change fortement.

Ce phénomène est au cœur de TRPO et PPO.

## **28. L'idée de la Trust Region**

Nous voulons maximiser le Surrogate Objective, mais uniquement dans une région où l'approximation reste suffisamment fiable.

Nous pourrions imposer :

\\[ \\|\theta-\theta\_{\text{old}}\\|\_2\leq\epsilon. \\]

Mais cette contrainte n'est pas idéale.

Pourquoi ?

Parce que ce qui nous intéresse, ce n'est pas réellement la distance entre les paramètres de deux réseaux de neurones. C'est la différence entre leurs comportements.

Deux réseaux peuvent avoir des paramètres proches et produire des distributions très différentes.

Inversement, deux réseaux peuvent avoir des paramètres assez différents et représenter des politiques similaires.

Nous voulons donc mesurer une distance dans l'espace des distributions.

## **29. Divergence de Kullback-Leibler**

La divergence KL entre deux distributions est définie par :

\\[ \boxed{ D\_{KL}(p\Vert q) = \mathbb E\_{x\sim p} \left[ \log\frac{p(x)}{q(x)} \right] } \\]

Dans notre cas :

\\[ D\_{KL} \left( \pi\_{\text{old}}(\cdot\mid s) \Vert \pi\_\theta(\cdot\mid s) \right). \\]

Cette divergence nous indique à quel point la nouvelle politique diffère de l'ancienne dans un état donné.

Ancienne politique

60 %

40 %

Nouvelle politique

60 %

40 %

Action 1

Action 2

Divergence KL

# **0.00000**

Ratio de l'action 1

# **1.000**

Retrouver l'ancienne politique

TRPO propose alors de résoudre un problème d'optimisation sous contrainte :

\\[ \boxed{ \begin{aligned} \max\_\theta\quad& \mathbb E\_{\text{old}} [\rho_t(\theta)\hat A_t]\\\ \text{sous contrainte}\quad& \mathbb E\_{s\sim d^{\pi\_{\text{old}}}} \left[ D\_{KL}(\pi\_{\text{old}}\Vert\pi\_\theta) \right] \leq\delta. \end{aligned} } \\]

L'objectif est d'améliorer la politique tout en maintenant une distance limitée avec l'ancienne.

## **30. Justification théorique de TRPO**

Le résultat théorique qui motive TRPO permet de borner la différence entre le Surrogate Objective et la performance réelle.

Définissons le surrogate avec son échelle originale :

\\[ \mathcal S\_\pi(\pi') = J(\pi) + \frac1{1-\gamma} \mathbb E\_{s\sim d^\pi,a\sim\pi'} [A^\pi(s,a)]. \\]

Posons :

\\[ \alpha\_{\text{TV}} = \max_s D\_{\text{TV}} (\pi(\cdot\mid s),\pi'(\cdot\mid s)) \\]

et :

\\[ A\_{\max}=\max\_{s,a}|A^\pi(s,a)|. \\]

Une borne classique est :

\\[ \boxed{ J(\pi') \geq \mathcal S\_\pi(\pi') - \frac{4\gamma A\_{\max}}{(1-\gamma)^2} \alpha\_{\text{TV}}^2 } \\]

La borne repose sur des hypothèses de valeurs bornées et sur une divergence maximale entre politiques.

Ce résultat nous dit que maximiser le surrogate seul ne suffit pas. Il faut également empêcher les deux politiques de devenir trop différentes.

La divergence KL permet de contrôler la divergence en variation totale grâce à l'inégalité de Pinsker :

\\[ D\_{\text{TV}}(p,q) \leq \sqrt{\frac12D\_{KL}(p\Vert q)}. \\]

L'article TRPO de 2015 s'appuie sur cette famille de résultats d'amélioration de politique. L'algorithme pratique remplace cependant la contrainte maximale théorique par une contrainte moyenne approximative. Il ne faut donc pas confondre la garantie théorique idéale avec une garantie de réussite de chaque mise à jour d'une implémentation réelle.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://proceedings.mlr.press\&sz=32)

Proceedings of Machine Learning Research+1



## **31. Comment TRPO résout-il ce problème d'optimisation ?**

Posons :

\\[ \Delta\theta=\theta-\theta\_{\text{old}}. \\]

Nous effectuons un développement de Taylor à l'ordre 1 du Surrogate Objective :

\\[ L(\theta) \approx L(\theta\_{\text{old}}) + g^\top\Delta\theta. \\]

Puis un développement à l'ordre 2 de la divergence KL :

\\[ D\_{KL}(\theta\_{\text{old}},\theta) \approx \frac12\Delta\theta^\top F\Delta\theta. \\]

La matrice \\(F\\) est la Fisher Information Matrix de la politique, évaluée à \\(\theta\_{\text{old}}\\).

Nous obtenons le problème approché :

\\[ \begin{aligned} \max\_{\Delta\theta}\quad& g^\top\Delta\theta\\\ \text{sous contrainte}\quad& \frac12\Delta\theta^\top F\Delta\theta \leq\delta. \end{aligned} \\]

Utilisons un multiplicateur de Lagrange \\(\eta\\) :

\\[ \mathcal L(\Delta\theta,\eta) = g^\top\Delta\theta -\eta\left( \frac12\Delta\theta^\top F\Delta\theta-\delta \right). \\]

En dérivant :

\\[ g-\eta F\Delta\theta=0. \\]

Donc :

\\[ \Delta\theta=\frac1\eta F^{-1}g. \\]

En imposant la contrainte active, nous obtenons :

\\[ \boxed{ \Delta\theta^\* = \sqrt{ \frac{2\delta}{g^\top F^{-1}g} } F^{-1}g } \\]

sous l'hypothèse que \\(F\\) est inversible ou convenablement régularisée.

La direction :

\\[ F^{-1}g \\]

correspond au **Natural Policy Gradient**.

Schéma conceptuel : la géométrie de la région de confiance dépend de la sensibilité de la politique aux paramètres.

TRPO utilise notamment des méthodes de gradient conjugué et de recherche linéaire pour éviter d'inverser explicitement une matrice gigantesque.

Mais cela rend son implémentation plus complexe qu'une simple optimisation avec Adam.

Nous aimerions conserver l'idée de la Trust Region tout en utilisant une méthode d'optimisation du premier ordre.

C'est précisément la motivation de PPO.

# **PARTIE VII — Proximal Policy Optimization (PPO)**

## **32. Deux formulations possibles de PPO**

PPO reprend l'idée fondamentale de TRPO : améliorer la politique sans s'éloigner excessivement de celle qui a généré les expériences.

L'article original présente notamment deux formulations :

| Variante    | Principe                                           |
| ----------- | -------------------------------------------------- |
| PPO-Penalty | Ajouter une pénalité KL à l'objectif               |
| PPO-Clip    | Modifier directement le surrogate avec un clipping |

L'objectif est de pouvoir réaliser plusieurs epochs d'optimisation stochastique à partir d'un même batch.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv+1



## **33. PPO avec pénalité KL**

Une première solution serait de remplacer le problème sous contrainte de TRPO par :

\\[ \boxed{ L^{KL}(\theta)= \mathbb E\_{\text{old}} \left[ \rho_t(\theta)\hat A_t - \beta D\_{KL} (\pi\_{\text{old}}\Vert\pi\_\theta) \right] } \\]

Le premier terme cherche à améliorer la politique.

Le second pénalise les changements trop importants.

Nous avons ainsi transformé un problème d'optimisation sous contrainte en un problème d'optimisation classique avec régularisation.

La difficulté réside maintenant dans le choix de \\(\beta\\).

Un \\(\beta\\) trop grand empêche la politique d'apprendre suffisamment rapidement. Un \\(\beta\\) trop petit laisse la politique changer trop fortement.

PPO-Penalty peut ajuster dynamiquement ce coefficient en fonction de la KL observée.

Mais il existe une approche plus simple : PPO-Clip.

## **34. PPO-Clip : construire la formule progressivement**

Reprenons :

\\[ L^{CPI}(\theta) = \mathbb E\_{\text{old}} [\rho_t(\theta)\hat A_t]. \\]

avec :

\\[ \boxed{ \rho_t(\theta) = \frac{\pi\_\theta(a_t\mid s_t)} {\pi\_{\text{old}}(a_t\mid s_t)} } \\]

Ce ratio mesure le changement relatif de la probabilité d'une action.

Supposons :

\\[ \pi\_{\text{old}}(a_t\mid s_t)=0.4. \\]

| Nouvelle probabilité | Ratio | Interprétation               |
| -------------------- | ----- | ---------------------------- |
| 0.20                 | 0.5   | Probabilité divisée par deux |
| 0.32                 | 0.8   | Diminution de 20 %           |
| 0.40                 | 1.0   | Aucun changement             |
| 0.48                 | 1.2   | Augmentation de 20 %         |
| 0.80                 | 2.0   | Probabilité doublée          |

Nous aimerions empêcher l'objectif d'encourager des modifications excessives.

Introduisons :

\\[ \epsilon=0.2. \\]

Puis :

\\[ \boxed{ \bar\rho_t= \operatorname{clip} (\rho_t,1-\epsilon,1+\epsilon) } \\]

Dans notre exemple :

\\[ \bar\rho_t= \begin{cases} 0.8 & \rho_t<0.8\\\ \rho_t & 0.8\leq\rho_t\leq1.2\\\ 1.2 & \rho_t>1.2. \end{cases} \\]

Nous pourrions être tentés de définir :

\\[ L\_{\text{naïf}}(\theta) = \mathbb E[ \operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon) \hat A_t ]. \\]

Mais cette formulation présente un problème.

## **35. Pourquoi le clipping seul n'est-il pas suffisant ?**

Imaginons une bonne action :

\\[ \hat A_t=10. \\]

Supposons que, suite aux gradients d'autres exemples, sa probabilité ait fortement diminué.

Le ratio est désormais :

\\[ \rho_t=0.5. \\]

Nous aimerions augmenter sa probabilité, puisqu'il s'agit d'une bonne action.

Mais avec notre clipping naïf :

\\[ \operatorname{clip}(0.5,0.8,1.2)=0.8. \\]

L'objectif vaut :

\\[ L\_{\text{naïf}}=8. \\]

Or, pour tout \\(\rho_t<0.8\\), cet objectif est constant.

Donc :

\\[ \frac{\partial L\_{\text{naïf}}}{\partial\rho_t}=0. \\]

Nous avons supprimé le gradient qui nous aurait permis de corriger la diminution de probabilité de cette bonne action.

C'est exactement ce que nous ne voulons pas.

Nous souhaitons empêcher les changements excessifs dans la direction favorable, mais continuer à corriger les changements défavorables.

## **36. La solution de PPO : prendre le minimum**

PPO propose :

\\[ \boxed{ L^{CLIP}(\theta) = \mathbb E\_{\text{old}} \left[ \min\left( \rho_t(\theta)\hat A_t,\\; \bar\rho_t(\theta)\hat A_t \right) \right] } \\]

En développant \\(\bar\rho_t\\) :

\\[ \boxed{ L^{CLIP}(\theta) = \mathbb E\_{\text{old}} \left[ \min\left( \rho_t(\theta)\hat A_t,\\; \operatorname{clip} (\rho_t(\theta),1-\epsilon,1+\epsilon) \hat A_t \right) \right] } \\]

C'est la formule centrale de PPO-Clip.

L'utilisation du minimum permet de construire une version pessimiste du surrogate original.

En effet, point par point :

\\[ L_t^{CLIP}(\theta) \leq L_t^{CPI}(\theta). \\]

Attention, cela signifie une borne inférieure du surrogate non clippé, et non une borne inférieure garantie du véritable retour \\(J(\theta)\\).

## **37. Analyse mathématique : Advantage positif**

Supposons :

\\[ \hat A_t>0. \\]

Nous pouvons sortir ce coefficient positif du minimum :

\\[ L_t^{CLIP} = \hat A_t\min(\rho_t,\bar\rho_t). \\]

Étudions trois régions.

**Région 1 :**

\\[ \rho_t<1-\epsilon. \\]

Nous avons :

\\[ \bar\rho_t=1-\epsilon>\rho_t. \\]

Donc :

\\[ L_t^{CLIP}=\rho_t\hat A_t. \\]

Le gradient reste actif.

**Région 2 :**

\\[ 1-\epsilon\leq\rho_t\leq1+\epsilon. \\]

Nous avons :

\\[ \bar\rho_t=\rho_t. \\]

Donc :

\\[ L_t^{CLIP}=\rho_t\hat A_t. \\]

**Région 3 :**

\\[ \rho_t>1+\epsilon. \\]

Nous avons :

\\[ \bar\rho_t=1+\epsilon<\rho_t. \\]

Donc :

\\[ L_t^{CLIP}=(1+\epsilon)\hat A_t. \\]

L'objectif est désormais constant.

Nous obtenons :

\\[ \boxed{ L_t^{CLIP} = \hat A_t\min(\rho_t,1+\epsilon) \quad\text{si }\hat A_t>0 } \\]

Le gradient par rapport au ratio est :

\\[ \boxed{ \frac{\partial L_t^{CLIP}}{\partial\rho_t} = \begin{cases} \hat A_t & \rho_t<1+\epsilon\\\ 0 & \rho_t>1+\epsilon. \end{cases} } \\]

Au point de raccordement, la fonction n'est pas différentiable au sens classique.

**Nous cessons de récompenser l'augmentation excessive de la probabilité d'une bonne action.**

## **38. Analyse mathématique : Advantage négatif**

Supposons maintenant :

\\[ \hat A_t<0. \\]

Multiplier par une quantité négative inverse l'ordre.

Nous avons donc :

\\[ \min(\rho_t\hat A_t,\bar\rho_t\hat A_t) = \hat A_t\max(\rho_t,\bar\rho_t). \\]

D'où :

\\[ \boxed{ L_t^{CLIP} = \hat A_t\max(\rho_t,1-\epsilon) \quad\text{si }\hat A_t<0 } \\]

Le gradient est :

\\[ \boxed{ \frac{\partial L_t^{CLIP}}{\partial\rho_t} = \begin{cases} 0 & \rho_t<1-\epsilon\\\ \hat A_t & \rho_t>1-\epsilon. \end{cases} } \\]

Nous cessons donc de récompenser une diminution excessive de la probabilité d'une mauvaise action.

Mais si cette mauvaise action devient plus probable, nous conservons le gradient nécessaire pour la décourager.

## **39. Visualisation complète de PPO-Clip**

C'est ici que les deux cas se rejoignent.

Advantage Â

## **1.0**

−2

0

+2

Clipping ε

**0.20**

Probability ratio ρ

**1.60**

PPO-Clip

Surrogate original

Objectif original

# **1.600**

Objectif clippé

# **1.200**

Objectif PPO final

# **1.200**

Dérivée par rapport à ρ

# **0**

Le clipping est actif : cette contribution ne fournit plus de gradient pour pousser davantage le ratio dans la direction favorable.

Advantage positifAdvantage négatif

Essaie particulièrement les quatre situations suivantes :

| Situation                                 | Ratio | Effet de PPO                       |
| ----------------------------------------- | ----- | ---------------------------------- |
| Bonne action devenue trop probable        | 1.5   | Arrêter de l'encourager davantage  |
| Bonne action devenue moins probable       | 0.5   | Continuer à l'encourager           |
| Mauvaise action devenue trop peu probable | 0.5   | Arrêter de la décourager davantage |
| Mauvaise action devenue plus probable     | 1.5   | Continuer à la décourager          |

C'est cette asymétrie qui rend le `min` indispensable.

## **40. Le gradient de PPO**

Nous savons que :

\\[ \nabla\_\theta\rho_t(\theta) = \rho_t(\theta) \nabla\_\theta\log\pi\_\theta(a_t\mid s_t). \\]

Lorsque le clipping est inactif :

\\[ \nabla\_\theta L_t^{CLIP} = \rho_t(\theta)\hat A_t \nabla\_\theta\log\pi\_\theta(a_t\mid s_t). \\]

Lorsque le clipping est actif dans la direction favorable :

\\[ \nabla\_\theta L_t^{CLIP}=0. \\]

Nous pouvons donc résumer, en dehors des points de raccordement :

\\[ \boxed{ \nabla\_\theta L_t^{CLIP} = \begin{cases} 0 & \hat A_t>0,\ \rho_t>1+\epsilon\\\ 0 & \hat A_t<0,\ \rho_t<1-\epsilon\\\ \rho_t\hat A_t\nabla\_\theta\log\pi\_\theta &\text{sinon}. \end{cases} } \\]

À la première mise à jour :

\\[ \rho_t(\theta\_{\text{old}})=1. \\]

Toutes les transitions sont dans la zone non clippée.

Nous retrouvons donc le Vanilla Policy Gradient.

Les différences apparaissent progressivement pendant les epochs suivantes, lorsque la nouvelle politique commence à s'éloigner de l'ancienne.

## **41. PPO impose-t-il réellement une limite de 20 % ?**

C'est une confusion fréquente.

Lorsque \\(\epsilon=0.2\\), PPO ne garantit pas que :

\\[ 0.8\leq\rho_t(\theta)\leq1.2. \\]

Il ne garantit pas non plus que :

\\[ D\_{KL}(\pi\_{\text{old}}\Vert\pi\_\theta) \leq\delta. \\]

Le clipping modifie l'objectif, mais ne projette pas les paramètres dans un ensemble admissible.

Prenons une action pour laquelle :

\\[ \hat A_t=10,\qquad \rho_t=1.5. \\]

Sa contribution au gradient est nulle.

Mais les paramètres du réseau sont partagés entre plusieurs états et plusieurs actions.

Une mise à jour produite par une autre transition peut encore modifier la probabilité de cette action.

C'est pourquoi PPO-Clip est une approximation pratique de la philosophie des Trust Regions, et non une véritable contrainte de Trust Region.

Certaines implémentations surveillent également la KL et arrêtent les epochs prématurément si elle devient trop grande.

# **PARTIE VIII — L'algorithme PPO complet**

## **42. Quels modèles utilisons-nous ?**

Dans PPO standard, nous avons principalement deux modèles :

\\[ \boxed{\pi\_\theta(a\mid s)} \\]

pour l'Actor, et :

\\[ \boxed{V\_\phi(s)} \\]

pour le Critic.

Ils peuvent être deux réseaux indépendants, ou partager un backbone avec deux têtes de prédiction différentes.

Exemple d'architecture Actor-Critic avec paramètres partagés.

Le Critic apprend à estimer la valeur des états visités par l'Actor.

Il ne choisit pas directement les actions.

## **43. Phase 1 : collecte des Rollouts**

Au début d'une itération PPO, nous considérons les paramètres actuels comme :

\\[ \theta\_{\text{old}}, \qquad \phi\_{\text{old}}. \\]

Nous collectons un ensemble de transitions :

\\[ \mathcal D= \\{(s_t,a_t,r_t,s\_{t+1})\\}\_{t=1}^{M}. \\]

Pour chaque transition, nous stockons également :

\\[ \log\pi\_{\theta\_{\text{old}}}(a_t\mid s_t) \\]

et :

\\[ V\_{\phi\_{\text{old}}}(s_t). \\]

Nous conservons aussi les indicateurs de fin d'épisode.

Le Rollout Buffer contient alors :

| Donnée                     | Rôle                               |
| -------------------------- | ---------------------------------- |
| `observations`             | Entrées des réseaux                |
| `actions`                  | Actions réellement échantillonnées |
| `rewards`                  | Récompenses observées              |
| `old_log_probs`            | Calcul du ratio PPO                |
| `old_values`               | Calcul de GAE                      |
| `terminated` / `truncated` | Gestion des fins d'épisodes        |
| `advantages`               | Signal d'entraînement de l'Actor   |
| `returns`                  | Targets d'entraînement du Critic   |

Contrairement à REINFORCE Monte Carlo classique, il n'est pas nécessaire que tous les épisodes soient terminés.

PPO peut collecter un nombre fixé de transitions, puis utiliser le Critic pour estimer la valeur à la frontière du rollout.

## **44. Phase 2 : calcul des Advantages**

Une fois le batch collecté, nous calculons :

\\[ \delta_t= r_t+\gamma V\_{\phi\_{\text{old}}}(s\_{t+1}) - V\_{\phi\_{\text{old}}}(s_t). \\]

Puis :

\\[ \hat A_t = \delta_t+\gamma\lambda\hat A\_{t+1}. \\]

En tenant compte des fins d'épisodes, nous devons empêcher la propagation des Advantages entre deux épisodes indépendants.

Les targets du Critic sont :

\\[ \boxed{ \hat R_t=\hat A_t+V\_{\phi\_{\text{old}}}(s_t) } \\]

Ces deux quantités sont généralement calculées une fois avant les epochs PPO.

### **44.1. Advantage Normalization**

De nombreuses implémentations normalisent également les Advantages :

\\[ \boxed{ \tilde A_t= \frac{\hat A_t-\mu_A} {\sigma_A+\varepsilon\_{\text{num}}} } \\]

où :

\\[ \mu_A=\frac1M\sum_t\hat A_t. \\]

Cette normalisation permet de mieux contrôler l'échelle des gradients de l'Actor.

Exemple illustratif de centrage et de réduction de l'échelle des Advantages.

Ce n'est pas une composante obligatoire de la définition mathématique de PPO.

Et contrairement à une baseline fixe indépendante des actions, une normalisation calculée à partir du batch entier peut modifier l'estimateur statistique. C'est principalement une heuristique de stabilisation.

Il est également important d'utiliser les Advantages **non normalisés** pour construire les value targets du Critic.

## **45. Phase 3 : calcul du ratio**

Pendant les epochs d'optimisation, nous recalculons les probabilités des mêmes actions sous les nouveaux paramètres :

\\[ \log\pi\_\theta(a_t\mid s_t). \\]

Le ratio est obtenu grâce à :

\\[ \boxed{ \rho_t(\theta) = \exp\left( \log\pi\_\theta(a_t\mid s_t) - \log\pi\_{\theta\_{\text{old}}}(a_t\mid s_t) \right) } \\]

Cette formulation est numériquement plus appropriée que de manipuler directement les probabilités.

Très important : les actions ne sont pas rééchantillonnées pendant cette étape.

Nous évaluons sous la nouvelle politique les actions qui ont réellement été générées par l'ancienne politique.

## **46. Phase 4 : les trois fonctions de perte**

### **46.1. Actor Loss**

Nous voulons maximiser :

\\[ L^{CLIP}(\theta). \\]

Comme PyTorch minimise les fonctions de perte :

\\[ \boxed{ \mathcal L\_{\text{actor}} = -\mathbb E_t \left[ \min( \rho_t\hat A_t, \operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon)\hat A_t ) \right] } \\]

### **46.2. Critic Loss**

Nous voulons que :

\\[ V\_\phi(s_t)\approx\hat R_t. \\]

Nous utilisons donc :

\\[ \boxed{ \mathcal L\_{\text{critic}} = \frac12\mathbb E_t \left[ (V\_\phi(s_t)-\hat R_t)^2 \right] } \\]

Certaines implémentations introduisent également du *Value Clipping* :

\\[ V\_{\text{clip}}(s_t) = V\_{\text{old}}(s_t) + \operatorname{clip} (V\_\phi(s_t)-V\_{\text{old}}(s_t),-\epsilon_v,\epsilon_v). \\]

La perte devient alors :

\\[ \begin{aligned} \mathcal L\_{\text{critic}}= \frac12\mathbb E_t\Big[ \max\big( &(V\_\phi(s_t)-\hat R_t)^2,\\\ &(V\_{\text{clip}}(s_t)-\hat R_t)^2 \big) \Big]. \end{aligned} \\]

Il s'agit d'une variante optionnelle. Son objectif est de décourager des changements excessifs des prédictions de valeur.

### **46.3. Entropy Bonus**

Une autre difficulté du Reinforcement Learning est la perte prématurée d'exploration.

Si notre politique devient :

\\[ \pi\_\theta=(0.999,0.001), \\]

alors la deuxième action devient très rarement explorée.

Nous pouvons donc encourager l'entropie de la distribution :

\\[ \boxed{ \mathcal H(\pi\_\theta(\cdot\mid s)) = -\sum_a\pi\_\theta(a\mid s) \log\pi\_\theta(a\mid s) } \\]

pour les actions discrètes.

**Entropie élevée**

a1

25%

a2

25%

a3

25%

a4

25%

Exploration importante

**Entropie faible**

a1

97%

a2

1%

a3

1%

a4

1%

Politique presque déterministe

### **46.4. Total Loss**

Nous réunissons les trois composantes :

\\[ \boxed{ \mathcal L\_{\text{PPO}} = \mathcal L\_{\text{actor}} + c_v\mathcal L\_{\text{critic}} - c_e\mathcal H } \\]

Par exemple :

\\[ c_v=0.5,\qquad c_e=0.01. \\]

Il s'agit de valeurs illustratives, et non de constantes universelles.

| Terme         | Fonction                             |
| ------------- | ------------------------------------ |
| Actor Loss    | Améliorer les décisions              |
| Critic Loss   | Apprendre à évaluer les états        |
| Entropy Bonus | Encourager l'exploration             |
| Clipping      | Décourager les changements excessifs |

## **47. Phase 5 : plusieurs epochs sur le même batch**

Supposons que nous collections \\(M\\) transitions.

Nous découpons ensuite le batch en mini-batches, et effectuons plusieurs epochs.

Rollout batch size2 048

Mini-batch size64

Nombre d'epochs

**10**

Mini-batches par epoch

# **32**

Gradient steps totaux

# **320**

Collectes de transitions

# **1**

Utilisations de chaque transition

# **10**

Sans early stopping et en parcourant intégralement le batch à chaque epoch.

C'est une différence majeure avec le Vanilla Policy Gradient.

Cependant, PPO reste généralement considéré comme un algorithme on-policy : il réutilise un batch récent pendant un nombre limité d'epochs, puis le remplace par de nouvelles données.

Ce n'est pas un algorithme off-policy avec un replay buffer conservant des expériences arbitrairement anciennes, comme DQN ou SAC.

## **48. Visualisation du cycle d'entraînement complet**

# **PARTIE IX — Exemple numérique complet de PPO**

## **49. Suivre une itération PPO avec un véritable exemple**

Considérons un environnement très simple comportant un seul état et deux actions.

Les récompenses sont :

\\[ R(a_0)=2,\qquad R(a_1)=6. \\]

Notre politique initiale est :

\\[ \pi\_{\text{old}}(a_0)=0.5, \qquad \pi\_{\text{old}}(a_1)=0.5. \\]

Supposons que notre Critic soit exact :

\\[ V^{\pi\_{\text{old}}}(s)=4. \\]

Les Advantages sont donc :

\\[ A(a_0)=2-4=-2 \\]

et :

\\[ A(a_1)=6-4=+2. \\]

Nous collectons un batch contenant autant d'occurrences de chaque action.

Le batch est désormais fixé.

### **49.1. Première epoch**

Initialement :

\\[ \pi\_\theta=\pi\_{\text{old}}. \\]

Les ratios valent :

\\[ \rho(a_0)=\rho(a_1)=1. \\]

L'objectif PPO vaut :

\\[ L^{CLIP} = \frac12(1\times-2+1\times2)=0. \\]

Attention : un objectif égal à zéro ne signifie pas que son gradient est nul.

Si nous paramétrons :

\\[ p=\pi\_\theta(a_1)=\sigma(\theta), \\]

alors localement :

\\[ L^{CPI}(p)=4p-2. \\]

Nous obtenons :

\\[ \frac{\partial L^{CPI}}{\partial\theta} = 4p(1-p). \\]

À \\(p=0.5\\) :

\\[ \frac{\partial L^{CPI}}{\partial\theta}=1. \\]

Nous disposons donc bien d'un signal d'amélioration.

### **49.2. Après quelques mises à jour**

Supposons que la politique devienne :

\\[ \pi\_\theta(a_0)=0.45,\qquad \pi\_\theta(a_1)=0.55. \\]

Les ratios sont :

\\[ \rho(a_0)=0.9, \qquad \rho(a_1)=1.1. \\]

Pour \\(\epsilon=0.2\\), les deux ratios se trouvent dans la région non clippée.

L'objectif vaut :

\\[ L^{CLIP} = \frac12(0.9(-2)+1.1(2)) =0.2. \\]

L'optimisation a amélioré le surrogate.

### **49.3. Après davantage de mises à jour**

Supposons maintenant :

\\[ \pi\_\theta(a_0)=0.3,\qquad \pi\_\theta(a_1)=0.7. \\]

Les ratios sont :

\\[ \rho(a_0)=0.6,\qquad \rho(a_1)=1.4. \\]

Sans clipping :

\\[ L^{CPI} = \frac12(0.6(-2)+1.4(2)) =0.8. \\]

Avec clipping :

\\[ L_0^{CLIP} = \min(-1.2,-1.6)=-1.6. \\]

\\[ L_1^{CLIP} = \min(2.8,2.4)=2.4. \\]

Donc :

\\[ L^{CLIP} = \frac12(-1.6+2.4) =0.4. \\]

Les deux contributions sont clippées.

Dans cet exemple simple, augmenter davantage la probabilité de la bonne action ne permet plus d'améliorer l'objectif PPO sur ce batch.

## **50. Simulation interactive de plusieurs epochs PPO**

Dans cette simulation, nous allons réellement effectuer des mises à jour du logit de notre politique de Bernoulli.

Nous comparons l'optimisation du surrogate sans clipping à PPO-Clip, sur exactement le même batch fixé.

Clipping ε

**0.20**

Learning rate

**0.15**

Gradient steps sur le batch

**15**

Sans clipping

PPO-Clip

Probabilité finale sans clipping

# **85.39 %**

Probabilité finale PPO

# **60.97 %**

Ratio final sans clipping

## **1.708**

Ratio final PPO

## **1.219**

Optimisation exacte d'un petit surrogate empirique, avec Critic parfait et Advantages fixés. Aucun nouveau rollout n'est effectué.

Tu peux observer deux phénomènes importants.

Premièrement, sans clipping, l'optimisation pousse progressivement la probabilité de la bonne action vers 1.

Deuxièmement, PPO cesse de fournir un signal d'amélioration supplémentaire lorsque les ratios dépassent les seuils favorables. La dernière mise à jour peut néanmoins dépasser ce seuil.

Dans ce bandit particulier, nous savons que la bonne action est réellement optimale : le clipping ne présente donc pas d'avantage pour la performance immédiate. L'exemple sert uniquement à isoler le mécanisme de PPO.

Dans un MDP complexe avec des Advantages bruités et une distribution des états dépendante de la politique, cette prudence peut devenir très utile.

Après cette phase, PPO collectera de nouvelles données avec la politique améliorée et pourra poursuivre son apprentissage.

# **PARTIE X — Implémentation PyTorch**

## **51. Architecture Actor-Critic**

Prenons un environnement avec un espace d'observations vectoriel et un espace d'actions discret.

Nous pouvons implémenter deux réseaux partageant le même backbone.

```
import torchimport torch.nn as nnimport torch.nn.functional as Ffrom torch.distributions import Categoricalclass ActorCritic(nn.Module):    def __init__(self, obs_dim, num_actions):        super().__init__()        self.backbone = nn.Sequential(            nn.Linear(obs_dim, 128),            nn.Tanh(),            nn.Linear(128, 128),            nn.Tanh(),        )        self.actor = nn.Linear(128, num_actions)        self.critic = nn.Linear(128, 1)    def forward(self, obs):        features = self.backbone(obs)        logits = self.actor(features)        values = self.critic(features).squeeze(-1)        dist = Categorical(logits=logits)        return dist, values    def get_action(self, obs):        dist, values = self(obs)        actions = dist.sample()        log_probs = dist.log_prob(actions)        return actions, log_probs, values
```

Notre modèle produit une distribution d'actions et une prédiction scalaire de la valeur.

## **52. Calcul de GAE**

Supposons que nous ayons collecté un rollout de longueur \\(T\\).

Nous avons besoin des récompenses, des valeurs actuelles, des valeurs suivantes et des indicateurs de terminaison.

```
@torch.no_grad()def compute_gae(    rewards,    values,    next_values,    terminated,    truncated,    gamma=0.99,    gae_lambda=0.95,):    advantages = torch.zeros_like(rewards)    last_gae = torch.zeros_like(rewards[0])    for t in reversed(range(len(rewards))):        bootstrap_mask = (            1.0 - terminated[t].float()        )        continuation_mask = (            1.0            - (terminated[t] | truncated[t]).float()        )        delta = (            rewards[t]            + gamma * bootstrap_mask * next_values[t]            - values[t]        )        last_gae = (            delta            + gamma * gae_lambda            * continuation_mask            * last_gae
```

Pourquoi avons-nous deux masks différents ?

Une véritable terminaison signifie que le futur est terminé. Il ne faut donc plus utiliser la valeur de l'état suivant.

Une troncature due à une limite de temps ne signifie pas nécessairement que le futur de la tâche est terminé. Nous pouvons continuer à bootstrapper sur la valeur de la dernière observation réelle, mais nous devons empêcher GAE de se propager dans le nouvel épisode qui suit un reset.

Ce code suppose notamment que `next_values` contient la valeur de la véritable observation suivante, et non celle d'un état réinitialisé automatiquement par l'environnement.

## **53. Implémentation du PPO Update**

```
def ppo_update(    # Quantités provenant du rollout    old_log_probs = old_log_probs.detach()    advantages = advantages.detach()    returns = returns.detach()    # Normalisation pour l'actor uniquement    advantages = (        advantages - advantages.mean()    ) / (        advantages.std(unbiased=False) + 1e-8    )    batch_size = observations.shape[0]    for epoch in range(num_epochs):        indices = torch.randperm(            batch_size,            device=observations.device        )        for start in range(            0, batch_size, minibatch_size        ):            mb = indices[                start:start + minibatch_size            ]            # Nouvelle politique et nouvelles valeurs            dist, new_values = model(                observations[mb]            )            new_log_probs = dist.log_prob(                actions[mb]            )            # Importance ratio            log_ratio = (                new_log_probs                - old_log_probs[mb]            )            ratio = log_ratio.exp()            # Surrogate original            surrogate_1 = (                ratio * advantages[mb]            )            # Surrogate clippé            surrogate_2 = torch.clamp(                ratio,                1 - clip_epsilon,                1 + clip_epsilon            ) * advantages[mb]            # Actor loss            actor_loss = -torch.min(                surrogate_1,                surrogate_2            ).mean()            # Critic loss            critic_loss = 0.5 * F.mse_loss(                new_values,                returns[mb]            )            # Entropy bonus
```

Toute la logique mathématique que nous avons développée se retrouve principalement dans ces lignes :

```
ratio = torch.exp(    new_log_probs - old_log_probs)surrogate_1 = ratio * advantagessurrogate_2 = torch.clamp(    ratio, 1 - epsilon, 1 + epsilon) * advantagesactor_loss = -torch.min(    surrogate_1,    surrogate_2).mean()
```

Tout le reste concerne principalement la collecte, l'estimation des Advantages, l'entraînement du Critic et la stabilisation numérique.

Note également que le *gradient clipping* via `clip_grad_norm_` est différent du *PPO ratio clipping*. Le premier contrôle la norme du gradient dans l'espace des paramètres. Le second modifie la fonction objectif en fonction des probabilités d'action.

## **54. Boucle globale d'entraînement**

```
model = ActorCritic(    obs_dim=obs_dim,    num_actions=num_actions,)optimizer = torch.optim.Adam(    model.parameters(),    lr=3e-4,)for iteration in range(num_iterations):    # 1. Collecter les expériences    # sans modifier les poids du modèle.    rollout = collect_rollouts(        env=env,        model=model,        num_steps=2048,    )    # 2. Construire les targets avec    # les anciennes estimations de valeur.    advantages, returns = compute_gae(        rewards=rollout.rewards,        values=rollout.values,        next_values=rollout.next_values,        terminated=rollout.terminated,        truncated=rollout.truncated,    )    # 3. Plusieurs epochs sur le même batch.    ppo_update(        model=model,        optimizer=optimizer,        observations=rollout.observations,        actions=rollout.actions,        old_log_probs=rollout.log_probs,        advantages=advantages,        returns=returns,    )    # 4. Le prochain rollout sera généré    # avec la nouvelle politique.
```

Cette implémentation est volontairement pédagogique : `collect_rollouts` reste à implémenter selon l'environnement utilisé. Ce n'est donc pas encore un script autonome et testé de bout en bout.

Elle suit également la convention pratique habituelle de pondération uniforme des transitions dans PPO. Pour reproduire exactement l'objectif actualisé défini au début du cours, il faudrait tenir compte de la distribution d'occupation actualisée ou des pondérations temporelles correspondantes.

# **PARTIE XI — Les difficultés pratiques de PPO**

## **55. Quels hyperparamètres contrôlent réellement PPO ?**

| Hyperparamètre               | Valeur illustrative  | Rôle                                 |
| ---------------------------- | -------------------- | ------------------------------------ |
| Learning rate                | \\(3\times10^{-4}\\) | Amplitude des mises à jour           |
| Discount factor \\(\gamma\\) | 0.99                 | Importance des récompenses futures   |
| GAE \\(\lambda\\)            | 0.95                 | Compromis biais-variance             |
| Clip epsilon                 | 0.2                  | Sensibilité aux changements de ratio |
| Rollout size                 | 2 048                | Quantité de nouvelles expériences    |
| Mini-batch size              | 64                   | Variabilité des gradients            |
| PPO epochs                   | 10                   | Réutilisation des données            |
| Value coefficient            | 0.5                  | Importance du Critic dans la loss    |
| Entropy coefficient          | 0.01                 | Niveau d'exploration encouragé       |
| Max gradient norm            | 0.5                  | Stabilisation des gradients          |

Ces hyperparamètres interagissent.

Par exemple, un learning rate élevé combiné à un nombre important d'epochs peut éloigner rapidement la politique de celle qui a généré le batch, malgré le clipping.

## **56. Quelles métriques surveiller pendant l'entraînement ?**

### **Average Return**

C'est la métrique principale. Elle indique si l'agent s'améliore réellement dans l'environnement.

### **Approximate KL**

Une estimation courante est :

\\[ \widehat{D}\_{KL} = \frac1M\sum_t \left[ (\rho_t-1)-\log\rho_t \right]. \\]

En espérance sous l'ancienne politique, cette expression correspond à la KL dans le cadre approprié.

Une KL trop élevée indique que la politique s'éloigne potentiellement trop de la politique de collecte.

### **Clip Fraction**

\\[ \boxed{ \text{ClipFraction} = \frac1M \sum_t \mathbf 1\_{\\{|\rho_t-1|>\epsilon\\}} } \\]

Elle mesure la proportion des ratios qui se trouvent en dehors de l'intervalle de clipping.

Elle ne représente pas exactement la proportion de contributions dont le gradient est nul, puisque cela dépend aussi du signe de l'Advantage.

### **Explained Variance du Critic**

\\[ \boxed{ EV= 1- \frac{\operatorname{Var}(\hat R-V\_\phi)} {\operatorname{Var}(\hat R)} } \\]

Lorsque la variance des targets est non nulle :

- \\(EV\approx1\\) : le Critic explique bien la variabilité des targets.
- \\(EV\approx0\\) : ses prédictions expliquent peu de variabilité.
- \\(EV<0\\) : ses erreurs ont une variance supérieure à celle des targets.

Cette métrique ne garantit pas que le Critic soit parfaitement calibré : une erreur constante peut notamment passer inaperçue.

#### **Exemple d'entraînement PPO relativement stable**

Données fictives à vocation pédagogique

Average Return

## **480**

Approximate KL

## **0.012**

Clip Fraction

## **18 %**

Explained Variance

## **0.91**

Il est possible que la PPO Loss diminue alors que le retour réel se dégrade. Il faut donc toujours surveiller les performances dans l'environnement, et non seulement les fonctions de perte.

## **57. Quels problèmes PPO ne résout-il pas ?**

Malgré toutes ces améliorations, PPO conserve plusieurs limitations.

Il ne résout pas automatiquement le problème des récompenses rares : si l'agent ne découvre jamais de récompense informative, le Critic peut lui aussi ne rien apprendre d'utile.

Il reste sensible à la qualité des Advantages, aux hyperparamètres, à l'initialisation, aux random seeds et à l'échelle des récompenses.

Il est également moins flexible que les algorithmes off-policy pour réutiliser des expériences anciennes.

Enfin, PPO-Clip ne possède pas de garantie générale d'amélioration monotone de la performance.

Il faut le considérer comme une combinaison d'approximations et de mécanismes pratiques permettant d'obtenir un algorithme relativement stable, et non comme une résolution exacte du problème d'optimisation du Reinforcement Learning.

# **PARTIE XII — Comprendre l'ensemble de la démarche**

## **58. Synthèse mathématique**

Nous sommes partis du problème fondamental :

\\[ \boxed{ J(\theta)=\mathbb E\_{\tau\sim\pi\_\theta}[R(\tau)] } \\]

Puis nous avons construit progressivement les différentes expressions.

**REINFORCE initial**

\\[ \hat g= R(\tau)\sum_t\nabla\_\theta\log\pi\_\theta(a_t\mid s_t) \\]

Problème : variance élevée et récompenses passées inutiles.

**REINFORCE avec Reward-to-Go**

\\[ \hat g= \sum_t\gamma^tG_t \nabla\_\theta\log\pi\_\theta(a_t\mid s_t) \\]

Problème : le Reward-to-Go reste une réalisation aléatoire du futur.

**REINFORCE avec baseline**

\\[ \hat g= \sum_t\gamma^t(G_t-V\_\phi(s_t)) \nabla\_\theta\log\pi\_\theta(a_t\mid s_t) \\]

Problème : l'estimation de la qualité d'une action dépend toujours du retour complet.

**Actor-Critic avec TD(0)**

\\[ \hat g= \sum_t\gamma^t \underbrace{ (r_t+\gamma V\_\phi(s\_{t+1})-V\_\phi(s_t)) }\_{\delta_t} \nabla\_\theta\log\pi\_\theta(a_t\mid s_t) \\]

Problème : biais potentiel introduit par un Critic imparfait.

**Actor-Critic avec GAE**

\\[ \hat A_t= \sum_l(\gamma\lambda)^l\delta\_{t+l} \\]

\\[ \hat g= \sum_t\gamma^t\hat A_t \nabla\_\theta\log\pi\_\theta(a_t\mid s_t) \\]

Problème : difficulté à réutiliser les anciennes données après une mise à jour.

**Surrogate Policy Gradient**

\\[ L^{CPI}(\theta)= \mathbb E\_{\text{old}} \left[ \frac{\pi\_\theta(a_t\mid s_t)} {\pi\_{\text{old}}(a_t\mid s_t)} \hat A_t \right] \\]

Problème : l'approximation se détériore lorsque la nouvelle politique s'éloigne excessivement de l'ancienne.

**TRPO**

\\[ \begin{aligned} \max\_\theta\quad& L^{CPI}(\theta)\\\ \text{s.c.}\quad& \mathbb E[D\_{KL}(\pi\_{\text{old}}\Vert\pi\_\theta)] \leq\delta \end{aligned} \\]

Problème : optimisation sous contrainte relativement complexe.

**PPO-Clip**

\\[ \boxed{ L^{CLIP}(\theta)= \mathbb E\_{\text{old}} \left[ \min\left( \rho_t\hat A_t,\\; \operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon) \hat A_t \right) \right] } \\]

Solution : une fonction objectif simple, optimisable par des méthodes du premier ordre, qui décourage les changements excessifs de politique.

## **59. Les trois problèmes fondamentaux derrière toutes ces méthodes**

**Problème 1 — Estimation du gradient**

Comment obtenir un signal d'apprentissage fiable avec peu de variance ?

Reward-to-Go, baseline, Critic, TD, GAE.

**Problème 2 — Exploitation des données**

Comment réutiliser des expériences générées avant la dernière mise à jour ?

Importance Sampling et Surrogate Objective.

**Problème 3 — Stabilité de l'optimisation**

Comment améliorer la politique sans détruire les comportements acquis ?

Trust Region, KL divergence et PPO-Clip.

Ces trois problèmes sont différents.

Le Critic et GAE cherchent principalement à améliorer l'estimation du signal d'apprentissage.

Le ratio d'importance permet principalement de réutiliser les expériences de l'ancienne politique.

Le clipping cherche principalement à contrôler la manière dont nous optimisons le surrogate.

## **60. Lien avec le post-training des LLMs**

Toute cette formulation peut être transposée à un modèle de langage autoregressif.

| Reinforcement Learning      | LLM                                                    |
| --------------------------- | ------------------------------------------------------ |
| État \\(s_t\\)              | Prompt et tokens déjà générés                          |
| Action \\(a_t\\)            | Prochain token                                         |
| Politique \\(\pi\_\theta\\) | Distribution du LLM sur le vocabulaire                 |
| Trajectoire \\(\tau\\)      | Réponse complète générée                               |
| Récompense                  | Score du Reward Model ou de l'environnement            |
| Critic                      | Value Head prédisant le retour futur                   |
| Advantage                   | Qualité estimée du token relativement au contexte      |
| Importance Ratio            | Rapport des probabilités du token entre les politiques |
| PPO-Clip                    | Stabilisation du post-training                         |

Pour un LLM, nous avons :

\\[ \pi\_\theta(a_t\mid s_t) = P\_\theta(y_t\mid x,y\_{\<t}). \\]

La formule PPO devient :

\\[ \rho_t= \frac{ P\_\theta(y_t\mid x,y\_{\<t}) }{ P\_{\theta\_{\text{old}}}(y_t\mid x,y\_{\<t}) }. \\]

Puis :

\\[ L_t^{PPO} = \min( \rho_t\hat A_t, \operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon)\hat A_t ). \\]

La logique mathématique reste la même.

Le post-training des LLMs peut également introduire une pénalité KL par rapport à un modèle de référence fixe, qu'il faut distinguer de la KL entre l'ancienne politique de collecte et la politique en cours d'optimisation.

# **61. Ressources pour approfondir**

Je te conseille de lire les ressources suivantes dans cet ordre, maintenant que tu disposes de la construction mathématique complète.

[Reinforcement Learning, second edition by Richard S. Sutton - Penguin Books Australia](https://images.openai.com/static-rsc-4/vUw2hs6UkQDxM3Wldo6IvljKjcSEbeSO1SUBQCLJjLOAT52xlsicEutCQIJdv6fSyZtBSFhCEEGo7FIWysxh7rlIdDymCeA646yQh91KpSipPwaHsCVLdD7FxGd0Fw0sxXKnXdTRhgqERCdRMRVAw3rOKNv33QqPPXj3VDS6wbs?purpose=inline)

**Reinforcement Learning: An Introduction — Sutton & Barto**

Chapitres 5, 6, 7 et surtout 13 : Monte Carlo, Temporal Difference, N-step Bootstrapping et Policy Gradient.

[Livre disponible en ligne](http://incompleteideas.net/book/the-book-2nd.html?utm_source=chatgpt.com)

**High-Dimensional Continuous Control Using Generalized Advantage Estimation — 2016**

Article original de GAE, particulièrement intéressant pour la dérivation des estimateurs de l'Advantage.

[Lire l'article](https://arxiv.org/abs/1506.02438?utm_source=chatgpt.com)

**Trust Region Policy Optimization — 2015**

À étudier pour comprendre le Performance Difference Lemma, l'amélioration de politique et les contraintes KL.

[Lire l'article](https://proceedings.mlr.press/v37/schulman15?utm_source=chatgpt.com)

**Proximal Policy Optimization Algorithms — 2017**

L'article original de PPO. Tu peux désormais comprendre pourquoi le surrogate, le ratio et le minimum apparaissent dans sa formulation.

[Lire l'article](https://doi.org/10.48550/arXiv.1707.06347?utm_source=chatgpt.com)

**OpenAI Spinning Up**

Une excellente ressource pour relier les équations aux algorithmes et aux implémentations.

[Vanilla Policy Gradient](https://spinningup.openai.com/en/latest/algorithms/vpg.html?utm_source=chatgpt.com) · [TRPO](https://spinningup.openai.com/en/latest/algorithms/trpo.html?utm_source=chatgpt.com) · [PPO](https://spinningup.openai.com/en/latest/algorithms/ppo.html?utm_source=chatgpt.com)

**L'intuition finale à retenir :** PPO ne cherche pas seulement à trouver une direction d'amélioration de la politique. Il cherche également à contrôler jusqu'où nous pouvons suivre cette direction, sachant que le gradient est estimé à partir d'expériences bruitées et que notre objectif d'optimisation n'est qu'une approximation locale de la véritable performance.