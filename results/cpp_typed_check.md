# Typed sentences: the browser page against the Python package

Written by `scripts/cpp_typed_check.py`. For each language, recordings whose prompt the page treats as a visitor's typed sentence: the page sends only the text to `scripts/text_targets_server.py`, gets the target back and scores the recording on the device (WebAssembly). Python: `Scorer(lang).score(audio, text)`, the default product with its own text front-end. Tolerance 1e-4 on every probability and score; timestamps and "heard instead" must match.

Recordings: FLEURS train (CC BY 4.0), none of them among the 60 parity clips, prompts of at most 200 characters; per language one prompt with a digit; Japanese and Mandarin prompts all contain kanji / Chinese characters. "Direct correlation" is the parity reference of `scripts/cpp_parity.py` (the pitch tracker's correlation summed directly); "unchanged" is the package as it is.

## Speech model: the single-thread build

| language | clips | target = phones_for | values compared | largest difference, direct correlation | over 1e-4 | largest difference, unchanged | clips within 1e-4, unchanged |
|---|---|---|---|---|---|---|---|
| en | 5 | 5 of 5 | 3,136 | 1.4e-06 | 0 | 1.4e-06 | 5 of 5 |
| de | 5 | 5 of 5 | 2,664 | 1.5e-06 | 0 | 1.9e-04 | 4 of 5 |
| es | 5 | 5 of 5 | 2,640 | 1.6e-06 | 0 | 1.6e-06 | 5 of 5 |
| fr | 5 | 5 of 5 | 2,342 | 2.5e-07 | 0 | 2.5e-07 | 5 of 5 |
| it | 5 | 5 of 5 | 3,276 | 9.0e-07 | 0 | 1.8e-05 | 5 of 5 |
| ja | 5 | 5 of 5 | 4,294 | 1.4e-06 | 0 | 1.4e-06 | 5 of 5 |
| ko | 5 | 5 of 5 | 2,306 | 1.5e-06 | 0 | 1.5e-06 | 5 of 5 |
| pt | 5 | 5 of 5 | 2,974 | 1.5e-06 | 0 | 1.5e-06 | 5 of 5 |
| ru | 5 | 5 of 5 | 2,862 | 3.1e-06 | 0 | 1.0e-02 | 4 of 5 |
| zh | 5 | 5 of 5 | 2,326 | 2.7e-06 | 0 | 2.7e-06 | 5 of 5 |

## Speech model: 4 threads

| language | clips | target = phones_for | values compared | largest difference, direct correlation | over 1e-4 | largest difference, unchanged | clips within 1e-4, unchanged |
|---|---|---|---|---|---|---|---|
| en | 5 | 5 of 5 | 3,136 | 1.3e-06 | 0 | 1.3e-06 | 5 of 5 |
| de | 5 | 5 of 5 | 2,664 | 1.5e-06 | 0 | 1.9e-04 | 4 of 5 |
| es | 5 | 5 of 5 | 2,640 | 1.6e-06 | 0 | 1.6e-06 | 5 of 5 |
| fr | 5 | 5 of 5 | 2,342 | 2.8e-07 | 0 | 2.8e-07 | 5 of 5 |
| it | 5 | 5 of 5 | 3,276 | 9.0e-07 | 0 | 1.8e-05 | 5 of 5 |
| ja | 5 | 5 of 5 | 4,294 | 1.9e-06 | 0 | 1.9e-06 | 5 of 5 |
| ko | 5 | 5 of 5 | 2,306 | 1.9e-06 | 0 | 1.9e-06 | 5 of 5 |
| pt | 5 | 5 of 5 | 2,974 | 1.3e-06 | 0 | 1.3e-06 | 5 of 5 |
| ru | 5 | 5 of 5 | 2,862 | 3.1e-06 | 0 | 1.0e-02 | 4 of 5 |
| zh | 5 | 5 of 5 | 2,326 | 2.9e-06 | 0 | 2.9e-06 | 5 of 5 |

Prompts:

- en `fleurs-en-train-14935545399474945569`: During the 1976 selections he advised Carter on foreign policy, then served as National Security Advisor (NSA) from 1977 to 1981, succeeding Henry Kissinger.
- en `fleurs-en-train-14256803970948631799`: But the Royal Navy was still much stronger than the German Navy (“Kriegsmarine”) and could have destroyed any invasion fleet sent across the English Channel.
- en `fleurs-en-train-12026678301668469671`: One of the world's richest people, Allen has reportedly invested much of his wealth in marine exploration and began his quest to find the Musashi out of a lifelong interest in the war.
- en `fleurs-en-train-14920241615698656076`: Last month a presidential commission recommended the prior CEP's resignation as part of a package of measures to move the country towards new elections.
- en `fleurs-en-train-12061954173548790352`: Out on the savanna, it is hard for a primate with a digestive system like that of humans to satisfy its amino-acid requirements from available plant resources.
- de `fleurs-de-train-13366130470663096638`: Eine wurde am 6. Juli an George Washington geschickt, der es seinen Truppen in New York am 9. Juli vorlesen ließ. Eine Kopie erreichte London am 10. August.
- de `fleurs-de-train-11513323920265126970`: Zwei Drittel der arbeitenden Venezolaner arbeiten im Dienstleistungsbereich, fast ein Viertel in der Industrie und ein Fünftel in der Landwirtschaft.
- de `fleurs-de-train-10656821184941438208`: Robert Hooke, ein Biologe aus England, entdeckte unter dem Mikroskop kleine Quadrate im Kork.
- de `fleurs-de-train-15402352877685176742`: Die Entscheidung von Rudd, das Klimaabkommen von Kyoto zu unterzeichnen, isoliert die Vereinigten Staaten, die nun die einzige entwickelte Nation sind, die dem Abkommen nicht zustimmen.
- de `fleurs-de-train-11603382118920654950`: Wie würde die Schwerkraft von Io auf mich wirken? Stünden Sie auf der Oberfläche von Io, würden Sie weniger wiegen als auf der Erde.
- es `fleurs-es-train-11357047870504604594`: Los dos equipos se encontrarían en la gran semifinal en la que Noosa fue vencida por 11 puntos.
- es `fleurs-es-train-14506521618707848402`: Experimentamos el tiempo como una serie de acontecimientos que pasan desde el futuro a través del presente hacia el pasado.
- es `fleurs-es-train-13037898085842818014`: Las moléculas de agua forman una película invisible sobre su superficie que permite que objetos como las agujas floten encima de ella.
- es `fleurs-es-train-1344409740850577912`: Sea cual sea el tiempo que podría pasarse atrapado en una montaña rusa, resultaría incómodo, como mínimo, y llevó al menos una hora lograr descender a la primera persona del juego».
- es `fleurs-es-train-12231177002494304283`: Todos podemos alcanzar la iluminación. Lo único que obstaculiza el camino es nuestra tensión y negatividad.
- fr `fleurs-fr-train-12780595679373482108`: On s'attend à ce que la plupart des billets d'événements coûtent entre 2 500 et 130 000 yens, les billets typiques coûtant environ 7 000 yens.
- fr `fleurs-fr-train-11945497428566227455`: "En ce qui concerne la situation financière mondiale, Zapatero a poursuivi en disant que ""le système financier fait partie de l’économie, un élément essentiel."
- fr `fleurs-fr-train-14787143149169877671`: Une maladie infectieuse est celle causée par un agent pathogène, tel qu'un virus, une bactérie, un champignon ou d’autres parasites.
- fr `fleurs-fr-train-14615416104433383474`: Ceci, cependant, est un problème très difficile à résoudre et il faudra de nombreuses années avant de voir construire des réacteurs à fusion fructueux.
- fr `fleurs-fr-train-12766412317667323466`: Chaque épisode de l’émission se concentrerait sur un thème d’un livre spécifique et explorerait ensuite ce thème à travers plusieurs histoires.
- it `fleurs-it-train-10960500945407208200`: Il Ninth Ward, dove l'uragano Katrina aveva provocato inondazioni alte fino a 20 piedi, in questo momento è quasi completamente sommerso poiché l'acqua ha superato l'argine vicino.
- it `fleurs-it-train-10341704242944440220`: I parassiti possono guastare il cibo, provocare irritazioni o, nella peggiore delle ipotesi, causare reazioni allergiche, oltre a trasmettere veleno o infezioni.
- it `fleurs-it-train-12133799470492514689`: Questo sport consiste principalmente nel combattimento tra due avversari, dove uno schermidore duella con l'altro.
- it `fleurs-it-train-15401785548114530994`: Perciò dovettero sbarazzarsi delle basi e delle navi britanniche in Egitto. A parte questo, non era previsto che le navi da guerra italiane facessero altro.
- it `fleurs-it-train-14130697974849386123`: Lo scaffolding può essere sia virtuale che reale. In altri termini, un insegnante è un esempio di "scaffolding", ma lo è anche il piccolo assistente a forma di graffetta di Microsoft Office.
- ja `fleurs-ja-train-13498286868177442320`: 暴風雨は、カーボベルデ諸島の西約645マイル(1040 km)の位置まで来ているが、上陸する前に散逸する可能性が高いと気象予報士は述べています。
- ja `fleurs-ja-train-10952446546766688047`: 特に、フランス語圏のベルギーやスイスの番号体系は、フランスで話されているフランス語とは異なる若干の特殊性を示し、一部の単語の発音も微妙に異なっています。
- ja `fleurs-ja-train-15978909009432644986`: ジェームズ・ユーイング将軍は、トレントン軽巡洋艦で民兵700人を連れて川を渡り、アサンピンク・クリークにかかる橋を奪取し、敵軍の逃亡を阻止しました。
- ja `fleurs-ja-train-11295628907776609931`: ジョン・グラントほか一部の人たちは、資金不足と教育テレビ番組に関する考え方の変化がシリーズ終了の一因であったと考えています。
- ja `fleurs-ja-train-12774771900665600207`: 幸いなことに、運転手は合理的に一貫性のある範囲内で行動する傾向があり、したがって、交通の流れはある程度の合理的な一貫性を持つ傾向があり、数学的に大まかに表すことができます。
- ko `fleurs-ko-train-16630274594052902397`: 이는 35mm 네거티브 필름의 거의 4배의 해상도를 내게 된다(3136 mm2 대 864).
- ko `fleurs-ko-train-16192631590700097648`: 글로벌 러닝 투어의 후속 주자인 고 런닝 투어는 4대륙의 관광 업체 수십 곳과 네트워크를 형성합니다.
- ko `fleurs-ko-train-15472103231789556112`: 독감 증상이 경미할 경우 환자들이 아무렇지 않게 일상생활을 하면서 더 많은 사람을 계속 감염시킬 수 있다는 우려가 있다.
- ko `fleurs-ko-train-15989215781611389599`: 오직 동물만이 뇌가 있다(비록 모든 동물이 그런 것은 아니다. 예를 들면 해파리는 뇌가 없다).
- ko `fleurs-ko-train-10743814072984497261`: 시위 주최 측은 베를린, 쾰른, 함부르크, 하노버와 같은 독일 도시에 약 10만 명이 참가했다고 말했습니다.
- pt `fleurs-pt-train-12598530298752796036`: Eles cancelaram a turnê após Steven Tyler, vocalista da banda, ter se machucado ao cair do palco durante uma apresentação em 5 de agosto.
- pt `fleurs-pt-train-14649122967069492783`: Os atiradores no teste suplementar de controle de pragas ficaram sob estreita supervisão dos engenheiros florestais enquanto o teste era monitorado e sua eficácia era avaliada.
- pt `fleurs-pt-train-13154726088581292524`: Cidadãos cubanos que são detentores de Green Cards americanos devem visitar um consulado equatoriano para obter uma dispensa dessa exigência.
- pt `fleurs-pt-train-12376883494205886949`: Existem muitas construções diferentes de olhos, variando em complexidade dependendo das exigências do organismo.
- pt `fleurs-pt-train-13331120210065035490`: A cidade de Victoria Falls está situada na parte oeste do Zimbábue, ao se cruzar a fronteira de Livingstone, na Zâmbia, e não muito longe de Botswana.
- ru `fleurs-ru-train-16159144768072992327`: Согласно труду Бартоломе де лас Касаса (История Индий) испанские завоеватели уничтожили около 100 000 индейцев Таино между 1492 и 1498 годами.
- ru `fleurs-ru-train-10437818016311558522`: Херши с Чейзом имплантировали свою ДНК в бактерию с помощью фагов, т. е. вирусов.
- ru `fleurs-ru-train-10107711059684621670`: Нелегальные спиртные напитки могут содержать различные опасные примеси, включая метиловый спирт, который в небольших дозах может вызвать слепоту или даже смерть.
- ru `fleurs-ru-train-11097125819720436029`: Люди намного превосходят остальные виды в способности читать чужие мысли.
- ru `fleurs-ru-train-15460443208741232812`: Если вы обнаружите, что переустанавливаете будильник во сне, то его можно поставить на другую сторону комнаты, что заставит вас встать с кровати, чтобы выключить его.
- zh `fleurs-zh-train-13734114139190449677`: 世界上有超过 5,000 种不同的语言，其中有 20 多种语言的使用者超过了 5,000 万人。
- zh `fleurs-zh-train-14203165129617353902`: 由于德国人在潜艇方面很成功，他们在战后不获托管大量潜艇。
- zh `fleurs-zh-train-4263843749783536378`: 收敛思维模式是通过结合不同的想法或领域来寻找解决方案的问题解决技巧。
- zh `fleurs-zh-train-253114324464194376`: 在吃树干之前，三角龙会用它强有力的喙嘴剥去树叶。
- zh `fleurs-zh-train-16076046128503130158`: 6 月 28 日，利比亚总督、墨索里尼的接班人伊塔洛·巴尔博元帅 (Marshal Italo Balbo) 在托布鲁克着陆时被友军误射致死。
