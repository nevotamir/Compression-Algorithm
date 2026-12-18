"""
Author: Nevo Tamir & other contributers in the future
Date:   17/12/2026

Description:
    Built-in training text for the tree codec's optional primer.

    A context-mixing model starts empty, so the first few kilobytes of a file
    are coded with poor statistics. With a primer, the encoder and the decoder
    both first run the model over this fixed text (nothing is written to the
    output), so the model already knows common English words and the
    MediaWiki / XML markup of Wikipedia dumps. The analyzer only selects it
    when it helps (text files). The text below was written for this project:
    made-up articles in Wikipedia style, not taken from any sample file.
    PRIMERS is part of the format: append new primers, never edit old ones.
"""

# ---- Imports ---- #


# ---- Constants ---- #

WIKI_TEXT = rb"""  <page>
    <title>River town</title>
    <id>10250</id>
    <revision>
      <id>40581123</id>
      <timestamp>2006-02-11T09:15:42Z</timestamp>
      <contributor>
        <username>Mapmaker</username>
        <id>20417</id>
      </contributor>
      <minor />
      <comment>/* History */ copyedit, added [[category]] and links</comment>
      <text xml:space="preserve">'''River town''' is a small [[town]] in the [[county]] of the same name, located on the west bank of the [[river]] in the [[United States]]. According to the [[2000 census]], the population was 4,512. It is the county seat and one of the oldest settlements in the [[state]].

== History ==
The area was first settled in the early [[18th century]] by farmers from [[England]] and [[Germany]]. The town was incorporated in 1851, and the [[railroad]] reached it in 1872. During the [[American Civil War]], the town served as a supply base. In the [[20th century]] its economy was based on [[agriculture]], [[mining]] and later [[tourism]].

== Geography ==
The town has a total area of 12.3 [[square kilometre|km&amp;sup2;]] (4.7 mi&amp;sup2;), of which 0.4 km&amp;sup2; is water. It lies at an elevation of about 300 [[metre|m]].

== Demographics ==
As of the [[census]] of 2000, there were 4,512 people, 1,820 households, and 1,190 families residing in the town. The [[population density]] was 366.8 people per square kilometre. The racial makeup of the town was 95.10% [[White (U.S. Census)|White]], 2.05% [[African American (U.S. Census)|African American]] and 1.25% from two or more races.

== See also ==
* [[List of towns in the state]]
* [[History of the region]]

== References ==
* {{cite book | author=Smith, John | title=A History of the Valley | publisher=University Press | year=1998 | isbn=0-19-512345-6}}
* &lt;ref&gt;[http://www.census.gov/ United States Census Bureau]&lt;/ref&gt;

== External links ==
* [http://www.example.org/ Official website]

{{geo-stub}}

[[Category:Towns in the United States]]
[[Category:Populated places established in 1851]]

[[de:River town]]
[[fr:River town]]
[[nl:River town]]
[[pl:River town]]</text>
    </revision>
  </page>
  <page>
    <title>Theory of numbers</title>
    <id>30716</id>
    <revision>
      <id>41194056</id>
      <timestamp>2006-03-04T17:42:08Z</timestamp>
      <contributor>
        <ip>130.94.122.199</ip>
      </contributor>
      <comment>rv vandalism</comment>
      <text xml:space="preserve">{{otheruses}}
In [[mathematics]], the '''theory of numbers''' is the branch of [[pure mathematics]] that studies the properties of [[integer]]s, especially the [[prime number]]s. It is one of the oldest fields of mathematics, and its results were known to the [[Ancient Greece|ancient Greeks]], to [[India]]n and to [[Islamic mathematics|Arab]] scholars.

A number ''p'' is called ''prime'' if it has no [[divisor]]s other than 1 and ''p'' itself. For example, the function ''f''(''n'') counts the primes less than ''n'':
:&lt;math&gt;\pi(n) \sim \frac{n}{\ln n}&lt;/math&gt;
This result is known as the [[prime number theorem]], and it was proved in 1896.

== Overview ==
The theory is usually divided into [[elementary number theory|elementary]], [[analytic number theory|analytic]] and [[algebraic number theory]]. Some of the most famous problems, such as [[Fermat's last theorem]] and the [[Riemann hypothesis]], can be stated in simple terms but have resisted proof for many years.

=== Early work ===
The first known proof that there are infinitely many primes was given by [[Euclid]] in his ''[[Euclid's Elements|Elements]]''. Later [[Pierre de Fermat]], [[Leonhard Euler]] and [[Carl Friedrich Gauss]] made important contributions; Gauss called it &quot;the queen of mathematics&quot;.

==Notes==
&lt;references/&gt;

[[Category:Number theory| ]]
[[Category:Mathematics]]</text>
    </revision>
  </page>
'''The Long Road''' is a [[1998 in film|1998]] [[drama film]] directed by an [[United Kingdom|English]] director and starring several well-known actors. It was released by [[Warner Bros.]] and became one of the most successful films of the year. The [[soundtrack]] was written by a famous [[composer]], and the film won two [[Academy Award]]s.

He was born in [[London]] on [[12 May]] [[1921]] and died on [[3 January]] [[1990]]. After he graduated from the [[University of Cambridge]], he worked as a [[journalist]] and later as a [[politician]]. In 1945 he was elected to the [[House of Commons of the United Kingdom|House of Commons]], where he served until 1970. He is best known for his books about the [[history]] of [[science]] and [[philosophy]], which have been translated into many [[language]]s.

The [[album]] was recorded in [[New York City]] and released in [[1994]] on [[Columbia Records]]. It reached number one on the [[Billboard 200]] and was certified [[platinum]]. The band later toured [[Europe]] and [[Japan]] with other [[rock music|rock]] groups.

The [[species]] is found in the [[tropical]] forests of [[South America]], where it feeds mainly on [[fruit]] and [[insect]]s. It was first described in 1850 by a [[British]] [[naturalist]]. Because of the loss of its [[habitat]], it is now considered an [[endangered species]].

The [[game]] was developed by a small [[company]] and published for the [[personal computer]] and several [[video game console]]s. The [[player]] controls a [[character]] who must solve puzzles and find a way through the [[world]]; it was praised for its [[story]], [[graphics]] and [[music]], although some critics thought it was too short.

The [[war]] began when the [[army]] crossed the border in the [[spring]]. Although the [[government]] had expected a short campaign, the fighting lasted for more than three years, and many thousands of people were killed. The peace [[treaty]], signed in the following year, gave most of the territory to the other side, and the [[king]] was forced to [[abdication|abdicate]].

The [[language]] is spoken by about two million people, mainly in the north of the [[country]]. It belongs to the same [[language family|family]] as the other languages of the region, and it is written with the [[Latin alphabet]]. There are many differences between the [[dialect]]s, but they are mutually intelligible.
"""

WIKI_MORE = rb"""'''Anna Weber''' (born [[4 April]] [[1952]]) is a [[Germany|German]] [[physicist]] and [[author]]. She studied at the [[University of Munich]] and received her [[Doctor of Philosophy|Ph.D.]] in 1979 for work on the [[theory]] of [[light]]. From 1985 to 2001 she was a [[professor]] at the [[Massachusetts Institute of Technology]], where her research focused on [[quantum mechanics]] and the [[structure]] of [[matter]]. She has written several popular books, including ''The Nature of Things'' (1990) and ''A Short History of Time and Space'' (1996), and she has received many [[award]]s for her work.

==Early life==
Weber was born in a small village near [[Hamburg]]. Her father was a [[teacher]] and her mother worked as a [[nurse]]. As a child she was interested in [[astronomy]], and at the age of twelve she built her own [[telescope]].

==Career==
After her [[graduation]], she joined a research group at [[CERN]] in [[Geneva]], [[Switzerland]]. In 1983 she published a paper on the [[electron]], which was widely cited. She later moved to the [[United States]], where she became one of the leading experts in the field.

==Selected works==
* ''The Nature of Things'' (1990)
* ''A Short History of Time and Space'' (1996)
* ''Light and Shadow'' (2003)

{{DEFAULTSORT:Weber, Anna}}
[[Category:1952 births]]
[[Category:Living people]]
[[Category:German physicists]]

'''Green Hill''' is a [[village]] and [[civil parish]] in the [[district]] of the same name in [[Yorkshire]], [[England]]. It is situated about 10 [[mile]]s (16&amp;nbsp;km) north of the city of [[York]]. The village has a [[church]], a [[school]] and a [[public house]]. At the [[United Kingdom Census 2001|2001 census]] it had a population of 1,234.

The name of the village comes from the [[Old English]] words for a green hill. It is mentioned in the [[Domesday Book]] of 1086. In the [[Middle Ages]] the land was owned by the [[monastery]], and later by a local family who built the [[manor house]].

== Sport ==
The local [[football (soccer)|football]] club was founded in 1889 and plays in the regional [[league]]. The village also has a [[cricket]] team, which won the county championship in 1974 and 1987.

'''The Example Party''' was a [[political party]] in [[Canada]], founded in [[1921]]. The party won 15 seats in the [[House of Commons of Canada|House of Commons]] at the [[Canadian federal election, 1925|1925 election]], but it lost most of them in the following [[election]]. Its leader was a former [[farmer]] and [[member of parliament]] from [[Ontario]]. In 1932 it merged with other groups to form a new party.

{| class="wikitable"
|-
! Year !! Votes !! Seats
|-
| 1921 || 123,456 || 12
|-
| 1925 || 234,567 || 15
|-
| 1930 || 98,765 || 3
|}

The '''red fox''' (''Vulpes vulpes'') is the largest of the true [[fox]]es and the most widely distributed member of the [[order (biology)|order]] [[Carnivora]]. It is present across the entire [[Northern Hemisphere]], from the [[Arctic Circle]] to [[North Africa]], [[Central America]] and [[Asia]]. It has also been introduced to [[Australia]], where it is considered harmful to native [[mammal]]s and [[bird]] populations.

The [[computer]] is a [[machine]] that can be instructed to carry out sequences of [[arithmetic]] or [[logic]]al operations automatically via [[computer programming]]. Modern computers have the ability to follow generalized sets of operations, called [[program (computing)|programs]]. These programs enable computers to perform an extremely wide range of tasks. The first [[electronic]] digital computers were developed between 1940 and 1945 in the [[United Kingdom]] and the United States. Originally they were the size of a large room, consuming as much power as several hundred modern [[personal computer]]s.

The [[city]] has a [[humid subtropical climate]], with hot summers and mild winters. The average temperature in July is 27&amp;nbsp;&amp;deg;C (81&amp;nbsp;&amp;deg;F), and in January it is 6&amp;nbsp;&amp;deg;C (43&amp;nbsp;&amp;deg;F). Most of the rain falls between May and September.

The [[novel]] was first published in [[1925]] and is set in the [[1920s]] in [[New York]]. It tells the story of a young [[millionaire]] and his love for a woman he had met five years earlier. Although it was not a commercial success at the time, it is now regarded as one of the greatest works of [[American literature]], and it has been adapted for [[film]], [[television]] and the [[stage]] several times.

== Further reading ==
* {{cite journal | last=Brown | first=David | title=On the origin of the name | journal=Journal of History | volume=23 | issue=4 | pages=101&amp;ndash;120 | year=1987}}
* {{cite web | url=http://www.example.com/history.html | title=History of the city | accessdate=2006-01-15}}
"""

# More made-up pages in the style of a 2006 Wikipedia XML dump (page and
# revision headers, redirects, infoboxes, talk pages, interlanguage links).
# Unicode text, so it is kept as str and encoded to UTF-8.
WIKI_PAGES = r"""  <page>
    <title>Lake Morrow</title>
    <id>60441</id>
    <revision>
      <id>41230017</id>
      <timestamp>2006-02-21T10:18:03Z</timestamp>
      <contributor>
        <username>Geographer</username>
        <id>27750</id>
      </contributor>
      <comment>/* Ecology */ more detail</comment>
      <text xml:space="preserve">'''Lake Morrow''' is a [[freshwater]] [[lake]] in the north of the [[Canada|Canadian]] province of [[Manitoba]]. It covers an area of about 1,200&amp;nbsp;km&lt;sup&gt;2&lt;/sup&gt; and has a maximum depth of 68&amp;nbsp;m. The lake was formed at the end of the last [[ice age]], when the retreating [[glacier]]s left a deep basin in the [[Canadian Shield]]. It is drained by the Morrow River, which flows north into [[Hudson Bay]].

== History ==
The area around the lake has been inhabited by the [[Cree]] for thousands of years. The first [[Europe]]an to see it was a [[fur trade]]r of the [[Hudson's Bay Company]], who reached it in 1774 and named it after his home town in [[Scotland]]. A trading post was built on its eastern shore in 1790, and it remained in use until the 1930s.

== Ecology ==
The lake is home to many species of [[fish]], including [[northern pike]], [[walleye]] and [[lake trout]], and it is an important breeding area for [[waterfowl]]. Large parts of its shores are covered by [[boreal forest]] of [[spruce]], [[pine]] and [[birch]]. In 1998 the northern part of the lake was made a [[provincial park]].

[[Category:Lakes of Manitoba]]

[[fr:Lac Morrow]]</text>
    </revision>
  </page>
  <page>
    <title>Viktor Orlov</title>
    <id>47103</id>
    <revision>
      <id>40996512</id>
      <timestamp>2006-02-17T22:40:55Z</timestamp>
      <contributor>
        <username>Chessplayer</username>
        <id>58821</id>
      </contributor>
      <text xml:space="preserve">'''Viktor Alexandrovich Orlov''' ({{lang-ru|Виктор Александрович Орлов}}; born [[January 11]], [[1931]] in [[Leningrad]], died [[September 30]], [[2004]] in [[Moscow]]) was a [[Soviet Union|Soviet]] and [[Russia]]n [[chess]] player and [[chess composer]]. He was awarded the title of [[International Grandmaster]] by [[FIDE]] in 1957.

Orlov learned to play chess at the age of seven and won the championship of Leningrad in 1949. He played in eleven [[USSR Chess Championship]]s, with his best result a shared second place in 1958. In international tournaments he won first prize at [[Hastings International Chess Congress|Hastings]] 1961/62 and at [[Sarajevo]] 1964. He was known for his deep knowledge of the [[chess opening|opening]], especially the [[Sicilian Defence]], and he wrote several books on chess theory which were translated into many languages.

After retiring from competitive play he worked as a [[coach (sport)|trainer]] and as a [[journalist]] for the magazine ''[[64 (magazine)|64]]''.

==Notable games==
* Viktor Orlov vs [[Mikhail Tal]], Riga 1955, 1&amp;ndash;0
* [[David Bronstein]] vs Viktor Orlov, Moscow 1959, 0&amp;ndash;1

{{DEFAULTSORT:Orlov, Viktor}}
[[Category:1931 births]]
[[Category:2004 deaths]]
[[Category:Russian chess players]]
[[Category:Soviet chess players]]
[[Category:Chess grandmasters]]

[[de:Viktor Orlow]]
[[ru:Орлов, Виктор Александрович]]</text>
    </revision>
  </page>
  <page>
    <title>Operating system</title>
    <id>22194</id>
    <revision>
      <id>42004417</id>
      <timestamp>2006-02-28T19:02:14Z</timestamp>
      <contributor>
        <username>Kernelhacker</username>
        <id>33315</id>
      </contributor>
      <comment>Reverted edits by [[Special:Contributions/10.0.0.5|10.0.0.5]] to last version by Kernelhacker</comment>
      <text xml:space="preserve">An '''operating system''' ('''OS''') is the [[software]] that manages the [[computer hardware|hardware]] of a [[computer]] and provides common services for [[computer program]]s. It is the first program loaded when a computer is started, and it controls the [[central processing unit|processor]], [[computer memory|memory]], [[computer storage|storage]] and [[input/output]] devices. Examples of popular modern operating systems are [[Microsoft Windows]], [[Mac OS X]], [[Linux]] and other versions of [[Unix]].

== Functions ==
* '''[[Process management]]''': the operating system decides which program runs on the processor at any moment, so that many programs appear to run at the same time ([[computer multitasking|multitasking]]).
* '''[[Memory management]]''': it gives each program its own part of the memory and protects programs from each other, often using [[virtual memory]].
* '''[[File system]]s''': it stores data on [[hard disk]]s and other devices in named [[computer file|files]] and [[directory (file systems)|directories]].
* '''[[Device driver]]s''': small programs that allow the system to communicate with different kinds of hardware.
* '''[[User interface]]''': either a [[command line interface|command line]] or a [[graphical user interface]].

== History ==
The first computers of the late [[1940s]] had no operating system; programs were entered by hand using switches. In the [[1950s]] simple ''monitor'' programs were written to load jobs one after another ([[batch processing]]). In 1969 [[Ken Thompson]] and [[Dennis Ritchie]] at [[Bell Labs]] began work on [[Unix]], which was later rewritten in the [[C (programming language)|C programming language]] and became one of the most influential operating systems ever written. [[Personal computer]]s of the [[1980s]] used simpler systems such as [[CP/M]] and [[MS-DOS]].

== See also ==
* [[Comparison of operating systems]]
* [[Kernel (computer science)|Kernel]]
* [[List of operating systems]]

[[Category:Operating systems| ]]

[[de:Betriebssystem]]
[[es:Sistema operativo]]
[[fr:Système d'exploitation]]
[[it:Sistema operativo]]
[[ja:オペレーティングシステム]]
[[nl:Besturingssysteem]]
[[pl:System operacyjny]]
[[pt:Sistema operativo]]
[[ru:Операционная система]]
[[zh:操作系统]]</text>
    </revision>
  </page>
  <page>
    <title>Feast of the Lanterns</title>
    <id>83337</id>
    <revision>
      <id>39001276</id>
      <timestamp>2006-01-28T17:29:40Z</timestamp>
      <contributor>
        <username>Folklorist</username>
        <id>46612</id>
      </contributor>
      <text xml:space="preserve">The '''Feast of the Lanterns''' is a traditional [[festival]] held each autumn in several villages of northern [[Portugal]] and [[Galicia (Spain)|Galicia]]. On the night of the first [[full moon]] after the [[harvest]], people carry paper [[lantern]]s through the streets to the parish [[church (building)|church]], where a [[Mass (liturgy)|Mass]] is held at midnight. The festival is followed by a meal of [[bread]], [[wine]] and roasted [[chestnut]]s, and by music and [[folk dance|dancing]] until the morning.

The origin of the feast is not known. Some [[historian]]s believe that it goes back to a [[pre-Christian]] celebration of the end of the harvest, while others connect it with a [[plague]] in the [[16th century]], after which the villagers promised to light the way of the [[Virgin Mary]] every year. The custom almost disappeared in the [[20th century]], when many young people moved to the cities or emigrated to [[France]] and [[Brazil]], but it was revived in the 1980s and now attracts many [[tourism|tourists]].

[[Category:Festivals in Portugal]]
[[Category:Autumn festivals]]
[[Category:Catholic holy days]]</text>
    </revision>
  </page>
  <page>
    <title>Template talk:Infobox Town</title>
    <id>94011</id>
    <revision>
      <id>41775003</id>
      <timestamp>2006-02-26T08:15:37Z</timestamp>
      <contributor>
        <username>Templatefixer</username>
        <id>66105</id>
      </contributor>
      <text xml:space="preserve">== Population field ==
Should the population field include the year of the census? At the moment many articles just give a number without a source. --[[User:Templatefixer|Templatefixer]] 08:15, 26 February 2006 (UTC)
:I agree, we could add a ''population_as_of'' parameter. I will try it on a test page first. [[User:Mapmaker|Mapmaker]] 12:02, 26 February 2006 (UTC)
::Done. Please tell me if something is broken. [[User:Mapmaker|Mapmaker]] 18:40, 26 February 2006 (UTC)</text>
    </revision>
  </page>
  <page>
    <title>Index of economics articles</title>
    <id>58770</id>
    <revision>
      <id>40877011</id>
      <timestamp>2006-02-16T09:55:21Z</timestamp>
      <contributor>
        <username>Economist</username>
        <id>17007</id>
      </contributor>
      <text xml:space="preserve">This is a list of articles related to [[economics]].

== A ==
[[Absolute advantage]] - [[Aggregate demand]] - [[Aggregate supply]] - [[Asset]] - [[Austrian School]]

== B ==
[[Balance of payments]] - [[Balance of trade]] - [[Bank]] - [[Bankruptcy]] - [[Barter]] - [[Bond (finance)|Bond]] - [[Budget deficit]] - [[Business cycle]]

== C ==
[[Capital (economics)|Capital]] - [[Capitalism]] - [[Central bank]] - [[Comparative advantage]] - [[Competition]] - [[Consumer price index]] - [[Cost-benefit analysis]] - [[Currency]]

== D ==
[[Deflation]] - [[Demand]] - [[Depression (economics)|Depression]] - [[Division of labour]]

== E ==
[[Economic growth]] - [[Economies of scale]] - [[Elasticity (economics)|Elasticity]] - [[Exchange rate]] - [[Externality]]

== I ==
[[Inflation]] - [[Interest rate]] - [[International trade]] - [[Investment]]

== M ==
[[Macroeconomics]] - [[Market economy]] - [[Microeconomics]] - [[Monetary policy]] - [[Money supply]] - [[Monopoly]]

[[Category:Economics lists]]</text>
    </revision>
  </page>
  <page>
    <title>AlgeriaGeography</title>
    <id>3201</id>
    <revision>
      <id>15898944</id>
      <timestamp>2002-02-25T15:43:11Z</timestamp>
      <contributor>
        <ip>Conversion script</ip>
      </contributor>
      <minor />
      <comment>Automated conversion</comment>
      <text xml:space="preserve">#REDIRECT [[Geography of Algeria]]
</text>
    </revision>
  </page>
  <page>
    <title>Mount Kessel</title>
    <id>44720</id>
    <revision>
      <id>40330981</id>
      <timestamp>2006-02-08T12:20:44Z</timestamp>
      <contributor>
        <username>Climber</username>
        <id>60032</id>
      </contributor>
      <comment>added elevation, references</comment>
      <text xml:space="preserve">'''Mount Kessel''' is a [[mountain]] in the [[Alps]], on the border between [[Austria]] and [[Italy]]. With an [[elevation]] of 3,412&amp;nbsp;[[metre|m]] (11,194&amp;nbsp;[[foot (unit of length)|ft]]) it is the highest peak of its range. The first recorded [[ascent]] was made in 1861 by two [[United Kingdom|British]] climbers and their local guide.

The mountain is formed mainly of [[limestone]] and [[granite]]. Its north face is covered by a small [[glacier]], which has been retreating since the end of the [[Little Ice Age]]. In summer the area is popular with [[hiking|hikers]], and several [[mountain hut]]s offer shelter. The nearest village is about 8&amp;nbsp;km to the south.

==References==
&lt;references/&gt;

{{Austria-geo-stub}}

[[Category:Mountains of Austria]]
[[Category:Mountains of Italy]]
[[Category:Alpine three-thousanders]]

[[de:Kesselspitze]]
[[it:Monte Kessel]]</text>
    </revision>
  </page>
  <page>
    <title>The Silent Garden</title>
    <id>63355</id>
    <revision>
      <id>41482290</id>
      <timestamp>2006-02-23T20:09:15Z</timestamp>
      <contributor>
        <username>Filmbuff</username>
        <id>47781</id>
      </contributor>
      <comment>/* Cast */</comment>
      <text xml:space="preserve">{{Infobox Film |
  name = The Silent Garden |
  director = [[Ingrid Holm]] |
  writer = Ingrid Holm&lt;br&gt;[[Peter Sand]] |
  starring = [[Lena Berg]]&lt;br&gt;[[Karl Moss]] |
  released = [[1962 in film|1962]] |
  runtime = 104 min. |
  language = [[Danish language|Danish]] |
}}
'''''The Silent Garden''''' ({{lang-da|''Den tavse have''}}) is a [[1962 in film|1962]] [[Denmark|Danish]] [[drama film]] written and directed by [[Ingrid Holm]]. It tells the story of an old [[gardener]] who lives alone after the death of his wife, and of the young girl who comes to work for him one summer. The film was shown at the [[Cannes Film Festival]], where it won a special prize of the [[jury]], and it is often listed among the best Danish films ever made.

==Plot==
Anders, a retired gardener, has not spoken to anyone in the village since his wife died. When his daughter sends her teenage child Marie to stay with him, he at first refuses to talk to her. Slowly, while they work together in the garden, the two learn to understand each other. At the end of the summer Marie returns to the city, and Anders goes to the village for the first time in years.

==Cast==
* [[Karl Moss]] as Anders
* [[Lena Berg]] as Marie
* [[Hanne Dahl]] as the daughter

==Reception==
The film was praised by critics for its photography and for the performance of Moss, who had been a stage actor for most of his career. Some critics compared it to the work of [[Ingmar Bergman]] and [[Carl Theodor Dreyer]].

[[Category:1962 films]]
[[Category:Danish films]]
[[Category:Drama films]]
[[Category:Black-and-white films]]</text>
    </revision>
  </page>
  <page>
    <title>Common blackbird</title>
    <id>25119</id>
    <revision>
      <id>41103322</id>
      <timestamp>2006-02-19T01:55:30Z</timestamp>
      <contributor>
        <username>Birdwatcher</username>
        <id>14468</id>
      </contributor>
      <text xml:space="preserve">{{Taxobox
| color = pink
| name = Common Blackbird
| status = LC
| regnum = [[Animal]]ia
| phylum = [[Chordate|Chordata]]
| classis = [[bird|Aves]]
| ordo = [[Passeriformes]]
| familia = [[Turdidae]]
| genus = ''[[Turdus]]''
| species = '''''T. merula'''''
| binomial = ''Turdus merula''
| binomial_authority = [[Carolus Linnaeus|Linnaeus]], [[1758]]
}}
The '''Common Blackbird''' (''Turdus merula'') is a species of [[thrush]]. It breeds in [[Europe]], [[Asia]] and [[North Africa]], and has been introduced to [[Australia]] and [[New Zealand]]. The adult male is entirely black except for a yellow [[eye]]-ring and [[beak|bill]], while the female and young birds are mainly dark brown.

The blackbird is [[omnivore|omnivorous]], eating a wide range of [[insect]]s, [[earthworm]]s, [[berry|berries]] and [[fruit]]s. It nests in [[tree]]s and [[hedge]]s, and the female lays three to five bluish-green [[egg (biology)|eggs]]. The male has a rich, melodious [[bird song|song]], which is often heard in towns and gardens in the early morning.

[[Category:Turdus]]
[[Category:Birds of Europe]]
[[Category:Birds of Asia]]

[[da:Solsort]]
[[de:Amsel]]
[[en:Common Blackbird]]
[[fr:Merle noir]]
[[nl:Merel]]
[[pl:Kos (ptak)]]</text>
    </revision>
  </page>
  <page>
    <title>Peter Hallam</title>
    <id>50982</id>
    <revision>
      <id>39940011</id>
      <timestamp>2006-02-04T09:30:12Z</timestamp>
      <contributor>
        <username>Politico</username>
        <id>39011</id>
      </contributor>
      <comment>/* Political career */ wikify</comment>
      <text xml:space="preserve">'''Sir Peter John Hallam''' ([[17 October]] [[1898]] &amp;ndash; [[2 May]] [[1971]]) was a [[United Kingdom|British]] [[Conservative Party (UK)|Conservative]] [[politician]] who served as [[Secretary of State for War]] from 1951 to 1955.

==Early life==
Hallam was the son of a [[Leeds]] [[merchant]]. He was educated at [[Harrow School]] and [[Trinity College, Cambridge]], and served in the [[Royal Artillery]] during the [[First World War]], when he was awarded the [[Military Cross]].

==Political career==
He was first elected to the [[House of Commons of the United Kingdom|House of Commons]] at the [[United Kingdom general election, 1929|1929 general election]] as [[Member of Parliament]] (MP) for [[Harrogate (UK Parliament constituency)|Harrogate]], and he held the seat until 1959. After serving as a junior minister in the [[Ministry of Supply]] during the [[Second World War]], he joined the [[Cabinet of the United Kingdom|Cabinet]] when [[Winston Churchill]] returned to power in 1951. He was [[knight]]ed in 1956 and created a [[life peer]] in 1960.

{{start box}}
{{succession box | title=[[Secretary of State for War]] | before=[[Emanuel Shinwell]] | after=[[Antony Head]] | years=1951&amp;ndash;1955}}
{{end box}}

[[Category:1898 births|Hallam, Peter]]
[[Category:1971 deaths|Hallam, Peter]]
[[Category:Conservative Party (UK) MPs]]
[[Category:UK MPs 1929-1931]]
[[Category:Secretaries of State for War (UK)]]</text>
    </revision>
  </page>
  <page>
    <title>Wikipedia:Sandbox</title>
    <id>16283</id>
    <revision>
      <id>42112011</id>
      <timestamp>2006-03-01T00:01:02Z</timestamp>
      <contributor>
        <username>Sandbot</username>
        <id>9901</id>
      </contributor>
      <text xml:space="preserve">{{Please leave this line alone (sandbox heading)}}
&lt;!-- Hello! Feel free to try your formatting and editing skills below this line. As this page is for editing experiments, this page will automatically be cleaned every 12 hours. --&gt;</text>
    </revision>
  </page>
  <page>
    <title>Photosynthesis</title>
    <id>24544</id>
    <revision>
      <id>41887104</id>
      <timestamp>2006-02-27T07:44:38Z</timestamp>
      <contributor>
        <username>Botanist</username>
        <id>28870</id>
      </contributor>
      <comment>/* Overview */ ce</comment>
      <text xml:space="preserve">'''Photosynthesis''' is the process by which [[plant]]s, [[alga]]e and some [[bacteria]] convert [[light]] [[energy]] into [[chemical energy]] stored in [[sugar]]s. In plants it takes place mainly in the [[leaf|leaves]], inside small structures called [[chloroplast]]s, which contain the green [[pigment]] [[chlorophyll]]. Photosynthesis is the source of almost all the [[oxygen]] in the [[Earth's atmosphere]] and of most of the energy used by [[life]] on Earth.

== Overview ==
The overall [[chemical reaction]] can be written as:
:6 CO&lt;sub&gt;2&lt;/sub&gt; + 6 H&lt;sub&gt;2&lt;/sub&gt;O + light &amp;rarr; C&lt;sub&gt;6&lt;/sub&gt;H&lt;sub&gt;12&lt;/sub&gt;O&lt;sub&gt;6&lt;/sub&gt; + 6 O&lt;sub&gt;2&lt;/sub&gt;
that is, [[carbon dioxide]] and [[water]] are turned into [[glucose]] and oxygen. The process has two stages. In the '''light-dependent reactions''', which take place in the [[thylakoid]] membranes, light is absorbed and used to make [[adenosine triphosphate|ATP]] and [[NADPH]]. In the '''[[Calvin cycle]]''', these are used to fix carbon dioxide into sugars.

== History ==
In the [[17th century]] the [[Flanders|Flemish]] scientist [[Jan Baptist van Helmont]] showed that the mass of a growing tree comes mostly from water and not from the soil. In 1771 [[Joseph Priestley]] found that a plant could &quot;restore&quot; air in which a candle had burned out, and in 1779 [[Jan Ingenhousz]] showed that light is necessary for this process.

== See also ==
* [[Cellular respiration]]
* [[Primary production]]
* [[Artificial photosynthesis]]

== External links ==
* [http://www.example.edu/biology/photo.html Photosynthesis explained]

[[Category:Photosynthesis| ]]
[[Category:Plant physiology]]
[[Category:Metabolism]]

[[ca:Fotosíntesi]]
[[de:Photosynthese]]
[[es:Fotosíntesis]]
[[fr:Photosynthèse]]
[[it:Fotosintesi clorofilliana]]
[[nl:Fotosynthese]]
[[pt:Fotossíntese]]
[[sv:Fotosyntes]]</text>
    </revision>
  </page>
  <page>
    <title>Kingdom of Varenia</title>
    <id>71102</id>
    <revision>
      <id>40701233</id>
      <timestamp>2006-02-13T16:48:27Z</timestamp>
      <contributor>
        <username>Medievalist</username>
        <id>36004</id>
      </contributor>
      <text xml:space="preserve">The '''Kingdom of Varenia''' was a [[medieval]] [[state]] in central [[Europe]] that existed from about 950 until 1526, when most of its territory was conquered by the [[Ottoman Empire]]. Its capital was the city of Varn, on the river [[Danube]].

== History ==
According to later [[legend]]s, the kingdom was founded by a [[prince]] who united several [[Slavic peoples|Slavic]] tribes. Its first king accepted [[Christianity]] in 973 and received a [[crown]] from the [[Pope]]. In the [[13th century]] the country was devastated by the [[Mongol invasion of Europe|Mongol invasion]], but it recovered under the next dynasty, when new towns were founded and [[German people|German]] settlers were invited to work in the [[silver]] [[mining|mines]].

The kingdom reached the height of its power in the [[14th century]], when its rulers also held the crowns of two neighbouring countries. A [[university]] was founded in the capital in 1367. In the [[15th century]] the nobles gained more and more power at the expense of the king, and the country was weakened by [[civil war]]s. After the defeat of the royal army at the [[Battle of Mohács]] in 1526, the kingdom was divided between the Ottomans and the [[Habsburg Monarchy|Habsburgs]].

== Rulers ==
* Stephen I (973&amp;ndash;1001)
* Ladislaus I (1001&amp;ndash;1038)
* Béla II (1131&amp;ndash;1141)
* Charles Robert (1308&amp;ndash;1342)
* Louis the Great (1342&amp;ndash;1382)

== See also ==
* [[List of medieval states]]
* [[History of Central Europe]]

[[Category:Former countries in Europe]]
[[Category:Medieval history]]
[[Category:States and territories established in the 950s]]</text>
    </revision>
  </page>
  <page>
    <title>User talk:Newcomer2006</title>
    <id>93500</id>
    <revision>
      <id>41955612</id>
      <timestamp>2006-02-28T03:22:10Z</timestamp>
      <contributor>
        <username>Helper</username>
        <id>11223</id>
      </contributor>
      <text xml:space="preserve">== Welcome! ==
Hello, and welcome to Wikipedia! Thank you for your contributions. Here are a few good links for newcomers:
* [[Wikipedia:The five pillars of Wikipedia|The five pillars of Wikipedia]]
* [[Wikipedia:How to edit a page|How to edit a page]]
* [[Wikipedia:Manual of Style|Manual of Style]]
I hope you enjoy editing here and being a [[Wikipedia:Wikipedians|Wikipedian]]! Please sign your name on talk pages using four tildes (~~~~). If you have any questions, ask me on [[User talk:Helper|my talk page]]. Again, welcome! --[[User:Helper|Helper]] 03:22, 28 February 2006 (UTC)</text>
    </revision>
  </page>
  <page>
    <title>Railway signalling</title>
    <id>37789</id>
    <revision>
      <id>41356901</id>
      <timestamp>2006-02-22T14:01:59Z</timestamp>
      <contributor>
        <username>Trainspotter</username>
        <id>52201</id>
      </contributor>
      <comment>/* Block systems */</comment>
      <text xml:space="preserve">'''Railway signalling''' is a system used to control [[train|railway traffic]] safely, to prevent trains from colliding. Because trains run on fixed [[rail tracks|rails]] and need a long distance to stop, the driver cannot simply see another train and stop in time; signals tell the driver whether the line ahead is clear.

== Block systems ==
Most railways are divided into sections called '''blocks'''. Only one train is allowed in a block at a time. At the start of each block there is a [[railway signal|signal]] which shows whether the block is free. In early systems the signals were worked by hand by a [[signalman]] in a [[signal box]], who communicated with the next box by [[telegraph]]. Later, [[track circuit]]s were introduced, which detect a train automatically, so that signals can change without a signalman.

== Signal types ==
* '''[[Semaphore signal|Semaphore signals]]''' use a moving arm; a horizontal arm means ''stop'', a raised or lowered arm means ''proceed''.
* '''[[Colour light signal]]s''' use red, yellow and green lamps, and have replaced semaphores on most main lines.
* '''[[Cab signalling]]''' shows the signal inside the driver's cab, which is needed for [[high-speed rail|high-speed]] lines.

== Accidents ==
Many of the rules of modern signalling were introduced after serious accidents. For example, after a collision near [[Armagh]] in [[Ireland]] in 1889, in which 80 people were killed, the [[Parliament of the United Kingdom|British Parliament]] made continuous automatic brakes and the block system compulsory on passenger lines.

[[Category:Railway signalling| ]]
[[Category:Rail transport]]

[[de:Eisenbahnsignal]]
[[fr:Signalisation ferroviaire]]
[[ja:鉄道信号機]]</text>
    </revision>
  </page>
  <page>
    <title>1754</title>
    <id>35660</id>
    <revision>
      <id>41702290</id>
      <timestamp>2006-02-25T19:33:41Z</timestamp>
      <contributor>
        <username>Chronologist</username>
        <id>8008</id>
      </contributor>
      <text xml:space="preserve">{{year nav|1754}}
'''1754''' was a [[common year starting on Tuesday]] of the [[Gregorian calendar]].

== Events ==
* [[May 28]] &amp;ndash; [[French and Indian War]]: The first fighting of the war takes place in western [[Pennsylvania]].
* [[July 3]] &amp;ndash; [[George Washington]] surrenders [[Fort Necessity]] to French forces.
* [[Columbia University]] is founded in [[New York City]] as King's College.

== Births ==
* [[February 2]] &amp;ndash; [[Charles Maurice de Talleyrand-Périgord]], French diplomat (died [[1838]])
* [[August 23]] &amp;ndash; [[Louis XVI of France|Louis XVI]], King of France (died [[1793]])

== Deaths ==
* [[April 15]] &amp;ndash; [[Jacopo Riccati]], Italian mathematician (born [[1676]])
* [[October 8]] &amp;ndash; [[Henry Fielding]], English novelist (born [[1707]])

[[Category:1754| ]]

[[de:1754]]
[[es:1754]]
[[fr:1754]]
[[it:1754]]
[[ja:1754年]]
[[pl:1754]]
[[sv:1754]]</text>
    </revision>
  </page>
  <page>
    <title>Harbin Institute of Music</title>
    <id>88902</id>
    <revision>
      <id>40550120</id>
      <timestamp>2006-02-10T23:12:48Z</timestamp>
      <contributor>
        <username>Musicologist</username>
        <id>70771</id>
      </contributor>
      <text xml:space="preserve">The '''Harbin Institute of Music''' is a [[conservatory]] in [[Harbin]], the capital of [[Heilongjiang]] province in north-eastern [[China]]. It was founded in 1928 by [[Russian people|Russian]] musicians who had settled in the city after the [[Russian Revolution of 1917|Russian Revolution]], and for many years most of its teachers were Russian. After 1949 it became part of the national system of higher education. Today it has about 2,000 students, who study [[piano]], [[violin]], [[voice (music)|voice]], [[composition (music)|composition]] and traditional [[Chinese music]].

The institute has its own [[orchestra]] and a [[concert hall]] with 800 seats, and every two years it organizes an international [[competition]] for young pianists.

[[Category:Music schools in China]]
[[Category:Educational institutions established in 1928]]
[[Category:Harbin]]</text>
    </revision>
  </page>
  <page>
    <title>Northfield Harbour</title>
    <id>31877</id>
    <revision>
      <id>42093315</id>
      <timestamp>2006-02-27T21:04:51Z</timestamp>
      <contributor>
        <username>Harbourmaster</username>
        <id>118204</id>
      </contributor>
      <comment>expanded history section, fixed links</comment>
      <text xml:space="preserve">{{Infobox Town
| name = Northfield Harbour
| country = [[Scotland]]
| population = 4,210
| established = 1612
}}
'''Northfield Harbour''' is a small [[port]] town on the east coast of [[Scotland]], at the mouth of the river of the same name. It was an important centre of the [[herring]] [[fishing industry]] in the [[19th century]], and today it is known for its [[harbour]], its [[lighthouse]] and its annual music [[festival]].

==History==
The first [[pier]] was built in 1612 by order of the local [[landowner]], and the town received a royal [[charter]] in 1660. During the [[Napoleonic Wars]] a small [[fort]] was built on the headland to protect the harbour from [[France|French]] [[privateer]]s. The arrival of the [[railway]] in 1854 allowed fresh fish to be sent to [[Edinburgh]] and [[London]], and by 1880 more than three hundred boats were working from the port. The industry declined after the [[First World War]], and many of the old [[warehouse]]s were later turned into houses and shops.

==Geography==
The town lies on a narrow strip of land between the [[sea]] and a range of low [[hill]]s. The [[climate]] is mild for its [[latitude]], because of the [[North Atlantic Current]], but strong winds are common in [[winter]].

==Economy==
Today the main sources of employment are [[tourism]], [[agriculture]] and the [[oil]] industry. A [[ferry]] service to the nearby islands runs twice a day in [[summer]].

==Notable people==
* [[James Reid (engineer)|James Reid]] (1801&amp;ndash;1877), engineer and inventor
* [[Margaret Allan]] (1890&amp;ndash;1962), novelist
* [[Thomas Kerr]] (born 1958), [[footballer]]

==See also==
* [[List of towns in Scotland]]
* [[Fishing industry in Scotland]]

==External links==
* [http://www.example.org/northfield Official website]

[[Category:Towns in Scotland]]
[[Category:Ports and harbours of Scotland]]

[[de:Northfield Harbour]]
[[fr:Northfield Harbour]]
[[nl:Northfield Harbour]]</text>
    </revision>
  </page>
  <page>
    <title>Carbon cycle (album)</title>
    <id>58410</id>
    <revision>
      <id>39871102</id>
      <timestamp>2006-02-03T14:22:09Z</timestamp>
      <contributor>
        <ip>192.168.20.14</ip>
      </contributor>
      <comment>/* Track listing */</comment>
      <text xml:space="preserve">''Carbon Cycle'' is the third [[studio album]] by the [[United States|American]] [[alternative rock]] band [[The Quiet Engines]], released on [[September 14]], [[1999]] by [[Capitol Records]]. It was produced by the band together with [[Mark Holden (producer)|Mark Holden]] and recorded over six months in [[Seattle]] and [[Los Angeles]].

The album was a commercial success, reaching number 7 on the [[Billboard 200]] and selling over one million copies in the United States. The single &quot;Paper Towns&quot; became the band's first top 40 hit. Critics praised the album for its darker sound and more personal [[lyrics]], although some reviewers felt that it was too long.

== Track listing ==
All songs written by [[Daniel Price]], except where noted.
# &quot;Open Water&quot; &amp;ndash; 4:12
# &quot;Paper Towns&quot; &amp;ndash; 3:48
# &quot;Iron and Salt&quot; (Price, Lewis) &amp;ndash; 5:01
# &quot;The Last Train&quot; &amp;ndash; 4:35
# &quot;Static&quot; &amp;ndash; 2:59
# &quot;Winter Light&quot; &amp;ndash; 6:20

== Personnel ==
* Daniel Price &amp;ndash; [[singing|vocals]], [[guitar]]
* Sarah Lewis &amp;ndash; [[bass guitar]], backing vocals
* Michael Grant &amp;ndash; [[drum kit|drums]], [[percussion]]

== Charts ==
{| class=&quot;wikitable&quot;
! Chart (1999) !! Peak position
|-
| U.S. ''Billboard'' 200 || 7
|-
| UK Albums Chart || 21
|-
| Canadian Albums Chart || 12
|}

[[Category:1999 albums]]
[[Category:The Quiet Engines albums]]
[[Category:Capitol Records albums]]</text>
    </revision>
  </page>
  <page>
    <title>Gerhard Lindqvist</title>
    <id>12095</id>
    <revision>
      <id>41155870</id>
      <timestamp>2006-02-19T08:47:33Z</timestamp>
      <contributor>
        <username>Historian42</username>
        <id>30551</id>
      </contributor>
      <minor />
      <comment>rv vandalism</comment>
      <text xml:space="preserve">'''Gerhard Lindqvist''' ([[March 3]], [[1847]] &amp;ndash; [[November 21]], [[1919]]) was a [[Sweden|Swedish]] [[chemist]] and [[mathematician]] who is best known for his work on the [[chemical equilibrium|equilibrium]] of [[gas]]es and for the equation that bears his name.

== Biography ==
Lindqvist was born in [[Uppsala]], the son of a [[Lutheran]] [[priest]]. He studied [[chemistry]] and [[physics]] at [[Uppsala University]], and in 1872 he went to [[Germany]] to work with [[Robert Bunsen]] in [[Heidelberg]]. After his return to Sweden he became [[professor]] of chemistry at the [[Royal Institute of Technology]] in [[Stockholm]], a post he held until his retirement in 1912. He was elected a member of the [[Royal Swedish Academy of Sciences]] in 1885.

== Work ==
In a series of papers published between 1879 and 1891, Lindqvist showed that the [[rate of reaction|rate]] of many reactions depends on the [[temperature]] in a simple way. His results were later used by [[Svante Arrhenius]] and others. He also wrote an important textbook on [[analytical chemistry]], which was translated into [[English language|English]], [[French language|French]] and [[Russian language|Russian]].

Lindqvist's equation states that
:&lt;math&gt;k = A e^{-E/(RT)}&lt;/math&gt;
where ''k'' is the rate constant, ''T'' is the [[absolute temperature]] and ''R'' is the [[gas constant]].

== Honours ==
* [[Davy Medal]] (1896)
* Foreign member of the [[Royal Society]] (1901)

== References ==
* {{cite book | last=Nilsson | first=Erik | title=Swedish Science in the Nineteenth Century | publisher=Oxford University Press | year=1988 | isbn=0-19-123456-7}}

{{DEFAULTSORT:Lindqvist, Gerhard}}
[[Category:1847 births]]
[[Category:1919 deaths]]
[[Category:Swedish chemists]]
[[Category:Members of the Royal Swedish Academy of Sciences]]

[[de:Gerhard Lindqvist]]
[[sv:Gerhard Lindqvist]]</text>
    </revision>
  </page>
  <page>
    <title>Battle of Red Ford</title>
    <id>77231</id>
    <revision>
      <id>40012877</id>
      <timestamp>2006-02-05T19:31:02Z</timestamp>
      <contributor>
        <username>Wargamer</username>
        <id>65410</id>
      </contributor>
      <text xml:space="preserve">{{Infobox Military Conflict
| conflict = Battle of Red Ford
| partof = the [[Hundred Years' War]]
| date = [[August 12]], [[1347]]
| place = near the river Ford, [[France]]
| result = [[England|English]] victory
}}
The '''Battle of Red Ford''' was fought on [[12 August]] [[1347]] between an [[England|English]] army under the [[Earl of Warwick]] and a larger [[France|French]] force. It was one of the first battles of the [[Hundred Years' War]] in which the English [[longbow]] played a decisive role.

==Background==
After the [[siege]] of the town of [[Calais]] the English army moved south to find food and to attack the lands of the French king. The French commander, who had about 12,000 men, hoped to stop the English at the only [[bridge]] over the river.

==The battle==
The English [[archer]]s took up a position on a low hill above the river. When the French [[knight]]s attacked across the ford, they were met by a storm of [[arrow]]s and many of their horses were killed. The attack was repeated three times, but each time it failed, and by the evening the French army had retreated. According to the [[chronicle]]s, more than 2,000 French soldiers were killed or [[prisoner of war|captured]], while the English lost fewer than 300 men.

==Aftermath==
The victory allowed the English to continue their campaign, and it greatly increased the reputation of the longbow. The battle is described in the [[Chronicles]] of [[Jean Froissart]].

[[Category:Battles of the Hundred Years' War]]
[[Category:1347]]
[[Category:Conflicts in 1347]]

[[fr:Bataille de Red Ford]]</text>
    </revision>
  </page>
  <page>
    <title>Tin</title>
    <id>5843</id>
    <revision>
      <id>41660012</id>
      <timestamp>2006-02-25T11:12:40Z</timestamp>
      <contributor>
        <username>Elemental</username>
        <id>9921</id>
      </contributor>
      <comment>/* Applications */ added link</comment>
      <text xml:space="preserve">'''Tin''' is a [[chemical element]] with the symbol '''Sn''' ([[Latin]]: ''stannum'') and [[atomic number]] 50. It is a soft, silvery-white [[metal]] that does not easily [[oxidation|oxidize]] in air, and it has been used since ancient times. Tin is obtained chiefly from the [[mineral]] [[cassiterite]], which contains [[tin dioxide]].

== Characteristics ==
Tin is a [[malleable]], [[ductile]] and highly [[crystal]]line metal. When a bar of tin is bent, a crackling sound known as the &quot;tin cry&quot; can be heard, caused by the crystals breaking. Below 13.2&amp;nbsp;[[Celsius|°C]] the metal slowly changes into a grey [[powder]], a process known as ''tin pest''.

== History ==
Tin was one of the earliest metals known to man. It was used in [[bronze]], an [[alloy]] of [[copper]] and tin, from about 3000 [[Before Christ|BC]], and the period in which bronze was widely used is known as the [[Bronze Age]]. The [[Phoenicia]]ns are said to have traded tin from [[Cornwall]] in [[Great Britain]].

== Applications ==
* [[Solder]], an alloy of tin and [[lead]], is used to join pipes and electric circuits.
* [[Tin plate]], steel coated with tin, is used to make food [[container]]s, the so-called [[tin can]]s.
* Tin [[compound (chemistry)|compounds]] are used in [[glass]] production and as [[catalyst]]s.

== See also ==
* [[Pewter]]
* [[Tin mining in Britain]]

{{Compact periodic table}}

[[Category:Chemical elements]]
[[Category:Post-transition metals]]

[[ar:قصدير]]
[[de:Zinn]]
[[es:Estaño]]
[[fr:Étain]]
[[it:Stagno (elemento)]]
[[ja:スズ]]
[[nl:Tin (element)]]
[[pl:Cyna]]
[[pt:Estanho]]
[[ru:Олово]]
[[sv:Tenn]]</text>
    </revision>
  </page>
  <page>
    <title>Talk:Tin</title>
    <id>5844</id>
    <revision>
      <id>38201157</id>
      <timestamp>2006-01-22T03:16:28Z</timestamp>
      <contributor>
        <username>Elemental</username>
        <id>9921</id>
      </contributor>
      <text xml:space="preserve">I think the article should say more about the uses of tin in the modern world. Does anyone have a good source? --[[User:Elemental|Elemental]] 03:16, 22 January 2006 (UTC)
:Good idea. I have added a few lines on solder and tin plate, but it still needs work. [[User:Metalhead|Metalhead]] 11:40, 23 January 2006 (UTC)</text>
    </revision>
  </page>
  <page>
    <title>Openframe</title>
    <id>90012</id>
    <revision>
      <id>41999021</id>
      <timestamp>2006-02-28T16:55:12Z</timestamp>
      <contributor>
        <username>Coder</username>
        <id>77012</id>
      </contributor>
      <comment>update version</comment>
      <text xml:space="preserve">'''Openframe''' is a [[free software|free]] and [[open source]] [[web application framework]] written in the [[Python (programming language)|Python]] [[programming language]]. It was first released in [[2003]] and is distributed under the [[BSD license]]. Openframe follows the [[model-view-controller]] pattern and includes an [[object-relational mapping]] layer, a [[template engine|template system]] and a built-in [[web server]] for development.

== History ==
The project was started by a group of developers at a small [[newspaper]] company in [[Kansas]], who needed a way to build [[database]]-driven [[website]]s quickly. The first public version, 0.9, appeared in July 2003, and version 1.0 was released in [[November 2005]].

== Features ==
* Automatic administration interface
* Support for several [[database management system]]s, including [[MySQL]], [[PostgreSQL]] and [[SQLite]]
* A [[cache (computing)|caching]] system
* [[Internationalization and localization|Internationalization]]

== Example ==
A simple view function looks like this:
&lt;pre&gt;
def index(request):
    items = Item.objects.all()
    return render(request, 'index.html', {'items': items})
&lt;/pre&gt;

== External links ==
* [http://www.example.com/ Openframe home page]

[[Category:Free software programmed in Python]]
[[Category:Web application frameworks]]</text>
    </revision>
  </page>
  <page>
    <title>Malaria (disambiguation)</title>
    <id>66120</id>
    <revision>
      <id>36600215</id>
      <timestamp>2006-01-09T22:01:47Z</timestamp>
      <contributor>
        <username>Doc</username>
        <id>4410</id>
      </contributor>
      <text xml:space="preserve">'''Malaria''' is an infectious disease caused by a [[parasite]].

'''Malaria''' may also refer to:
* ''[[Malaria (film)|Malaria]]'', a 1943 film
* ''[[Malaria (band)|Malaria!]]'', a German band of the 1980s
* [[Malaria (song)]], a song by a Japanese rock group

{{disambig}}</text>
    </revision>
  </page>
  <page>
    <title>Hanna Kowalska</title>
    <id>70219</id>
    <revision>
      <id>41800442</id>
      <timestamp>2006-02-26T13:38:20Z</timestamp>
      <contributor>
        <username>Sportsfan</username>
        <id>51009</id>
      </contributor>
      <text xml:space="preserve">'''Hanna Kowalska''' (born [[June 8]], [[1976]] in [[Kraków]]) is a former [[Poland|Polish]] [[tennis]] player. She turned professional in 1993 and won four singles titles on the [[WTA Tour]]. Her highest ranking was world number 14, which she reached in May 1999. She represented Poland at the [[1996 Summer Olympics]] in [[Atlanta, Georgia|Atlanta]] and at the [[2000 Summer Olympics]] in [[Sydney]].

After retiring in 2002 she became a [[coach (sport)|coach]] and a [[television]] commentator. She is married and has two children.

== Career finals ==
{| class=&quot;wikitable&quot;
|-
!Year!!Tournament!!Surface!!Opponent!!Score
|-
|1997||[[Warsaw]]||[[Clay court|Clay]]||[[Anna Fischer]]||6&amp;ndash;3, 6&amp;ndash;4
|-
|1999||[[Hamburg]]||Clay||[[Maria Lopez]]||7&amp;ndash;5, 3&amp;ndash;6, 6&amp;ndash;2
|}

[[Category:1976 births]]
[[Category:Living people]]
[[Category:Polish female tennis players]]
[[Category:Olympic tennis players of Poland]]

[[pl:Hanna Kowalska]]</text>
    </revision>
  </page>
  <page>
    <title>Group theory</title>
    <id>12603</id>
    <revision>
      <id>41020876</id>
      <timestamp>2006-02-18T05:51:19Z</timestamp>
      <contributor>
        <username>Algebraist</username>
        <id>23711</id>
      </contributor>
      <comment>/* Basic definitions */ clarify</comment>
      <text xml:space="preserve">In [[mathematics]], '''group theory''' is the study of [[group (mathematics)|groups]]. Groups are [[algebraic structure]]s that appear in almost every part of mathematics, and also in [[physics]] and [[chemistry]], where they describe the [[symmetry|symmetries]] of objects.

== Basic definitions ==
A '''group''' is a [[set (mathematics)|set]] ''G'' together with an [[binary operation|operation]] that combines any two elements ''a'' and ''b'' to form another element, written ''ab'' or ''a''&amp;middot;''b''. The operation must satisfy three [[axiom]]s:
# ''[[Associativity]]'': for all ''a'', ''b'' and ''c'' in ''G'', (''ab'')''c'' = ''a''(''bc'').
# ''[[Identity element]]'': there is an element ''e'' in ''G'' such that ''ea'' = ''ae'' = ''a'' for every ''a'' in ''G''.
# ''[[Inverse element]]'': for each ''a'' in ''G'' there is an element ''b'' in ''G'' with ''ab'' = ''ba'' = ''e''.

A group is called [[abelian group|abelian]] (or commutative) if ''ab'' = ''ba'' for all elements. The number of elements of a [[finite group]] is called its [[order (group theory)|order]]. By [[Lagrange's theorem (group theory)|Lagrange's theorem]], the order of any [[subgroup]] of a finite group divides the order of the group.

== History ==
The theory of groups developed from three main sources: [[number theory]], the theory of [[algebraic equation]]s, and [[geometry]]. The word ''group'' was first used in this sense by [[Évariste Galois]] in 1832.

== Examples ==
* The [[integer]]s with [[addition]] form an infinite abelian group.
* The [[symmetric group]] ''S''&lt;sub&gt;''n''&lt;/sub&gt; of all [[permutation]]s of ''n'' objects has order ''n''!.
* The non-zero [[real number]]s with [[multiplication]] form a group.

[[Category:Group theory| ]]

[[de:Gruppentheorie]]
[[es:Teoría de grupos]]
[[fr:Théorie des groupes]]
[[it:Teoria dei gruppi]]
[[ja:群論]]
[[pl:Teoria grup]]
[[ru:Теория групп]]
[[zh:群论]]</text>
    </revision>
  </page>
  <page>
    <title>United Mill Company</title>
    <id>88231</id>
    <revision>
      <id>40877612</id>
      <timestamp>2006-02-16T10:03:58Z</timestamp>
      <contributor>
        <username>Businessman</username>
        <id>81100</id>
      </contributor>
      <text xml:space="preserve">The '''United Mill Company''' was an [[United States|American]] [[textile]] manufacturer based in [[Lowell, Massachusetts]]. Founded in 1823 by a group of [[Boston]] merchants, it became one of the largest [[cotton]] mills in the country, employing more than 4,000 workers, most of them young women from the farms of [[New England]]. The company built [[canal]]s, [[dam]]s and housing for its workers, and it was one of the first in the United States to use [[water power]] on a large scale.

During the [[American Civil War]] the supply of cotton from the [[Southern United States|South]] was cut off, and the mills were closed for almost two years. The company never fully recovered, and in the early [[20th century]] it lost much of its business to mills in the South, where [[wage]]s were lower. It was finally closed in 1929, at the start of the [[Great Depression]]. Some of its buildings are now part of a [[national historical park]].

[[Category:Defunct companies of the United States]]
[[Category:Textile companies]]
[[Category:Companies established in 1823]]</text>
    </revision>
  </page>
  <page>
    <title>Saint Columba's Church</title>
    <id>91420</id>
    <revision>
      <id>42001883</id>
      <timestamp>2006-02-28T18:14:06Z</timestamp>
      <contributor>
        <username>Churchwarden</username>
        <id>102231</id>
      </contributor>
      <text xml:space="preserve">'''Saint Columba's Church''' is a [[Roman Catholic]] [[church (building)|church]] in the centre of [[Dublin]], [[Ireland]]. It was designed by the [[architect]] [[Patrick Byrne]] in the [[Gothic Revival architecture|Gothic Revival]] style and completed in 1862. The church has a tall [[spire]], which can be seen from many parts of the city, and its [[stained glass]] windows were made by a famous studio in [[Munich]].

The church is dedicated to [[Saint Columba]], the [[Irish people|Irish]] [[missionary]] who founded the [[monastery]] on the island of [[Iona]] in 563. According to tradition, Columba was born in [[County Donegal]] in 521, and he is one of the three [[patron saint]]s of Ireland, together with [[Saint Patrick]] and [[Saint Brigid]].

[[Category:Churches in Dublin]]
[[Category:Roman Catholic churches in Ireland]]
[[Category:Gothic Revival architecture in Ireland]]</text>
    </revision>
  </page>
""".encode("utf-8")

PRIMERS = [b"", WIKI_TEXT, WIKI_MORE + WIKI_TEXT, WIKI_PAGES + WIKI_MORE + WIKI_TEXT]


# ---- Classes ---- #


# ---- Functions ---- #
