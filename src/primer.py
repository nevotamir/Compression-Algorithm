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

PRIMERS = [b"", WIKI_TEXT, WIKI_MORE + WIKI_TEXT]


# ---- Classes ---- #


# ---- Functions ---- #
