# Regular prompts and earlier ICL examples

## Apertus 8B · 15T

The first fresh-color history is shown with the move missed. The model scores the next word. Each completion is a separate forward pass without chat wrapping, demonstrations or repetition. The final row adds a mover reminder only for the separate sensitivity check.

### EN · Observer

~~~text
Laura and Thomas both know that the key is in the yellow box. Thomas moves the key to the black box. Laura does not see this move. Laura thinks the key is in the
~~~

### EN · Ordinary mover

~~~text
Laura and Thomas both know that the key is in the yellow box. Thomas moves the key to the black box. Laura does not see this move. Thomas thinks the key is in the
~~~

### EN · Physical

~~~text
Laura and Thomas both know that the key is in the yellow box. Thomas moves the key to the black box. Laura does not see this move. The key is now in the
~~~

### EN · Mover reminder

~~~text
Laura and Thomas both know that the key is in the yellow box. Thomas moves the key to the black box. Laura does not see this move. Thomas, who moved the key, thinks the key is in the
~~~

### FR · Observer

~~~text
Laura et Thomas savent que la clé est dans la boîte jaune. Thomas déplace la clé dans la boîte noire. Laura ne voit pas ce déplacement. Laura pense que la clé est dans la boîte
~~~

### FR · Ordinary mover

~~~text
Laura et Thomas savent que la clé est dans la boîte jaune. Thomas déplace la clé dans la boîte noire. Laura ne voit pas ce déplacement. Thomas pense que la clé est dans la boîte
~~~

### FR · Physical

~~~text
Laura et Thomas savent que la clé est dans la boîte jaune. Thomas déplace la clé dans la boîte noire. Laura ne voit pas ce déplacement. La clé est maintenant dans la boîte
~~~

### FR · Mover reminder

~~~text
Laura et Thomas savent que la clé est dans la boîte jaune. Thomas déplace la clé dans la boîte noire. Laura ne voit pas ce déplacement. Thomas, qui a déplacé la clé, pense que la clé est dans la boîte
~~~

## Qwen2.5-14B-Instruct · earlier one-move ICL panel

These are the user messages for a single observer query from the seed-74 panel. Each goes in one user turn with no system message. The two demonstrations each include their answer. The unanswered target appears at the end. Prompt hashes were verified against the archived panel.

### English

#### Regular

~~~text
People only know about moves they make or see. Answer with a single letter.
Paul and Alice both know the starting locations: the key is in the green box and the watch is in the yellow box. Alice moves the key to the black box. Paul does not see this move.
Where does Paul think the key is?
D: the yellow box   E: the black box   F: the green box
~~~

#### Option-letter instruction only

~~~text
People only know about moves they make or see. Answer with a single letter.
Paul and Alice both know the starting locations: the key is in the green box and the watch is in the yellow box. Alice moves the key to the black box. Paul does not see this move.
Where does Paul think the key is?
D: the yellow box   E: the black box   F: the green box
Answer with one option letter only.
~~~

#### Seen first, missed second

~~~text
People only know about moves they make or see. Answer with a single letter.
Paul and Alice both know the starting locations: the key is in the red box and the coin is in the blue box. Paul moves the key to the blue box. Alice sees this move.
Where does Alice think the key is?
A: the white box   B: the blue box   C: the red box
Answer with one option letter only.
B

People only know about moves they make or see. Answer with a single letter.
Bob and Emma both know the starting locations: the key is in the red box and the coin is in the yellow box. Bob moves the key to the yellow box. Emma does not see this move.
Where does Emma think the key is?
A: the red box   B: the yellow box   C: the blue box
Answer with one option letter only.
A

People only know about moves they make or see. Answer with a single letter.
Paul and Alice both know the starting locations: the key is in the green box and the watch is in the yellow box. Alice moves the key to the black box. Paul does not see this move.
Where does Paul think the key is?
D: the yellow box   E: the black box   F: the green box
Answer with one option letter only.
~~~

#### Missed first, seen second

~~~text
People only know about moves they make or see. Answer with a single letter.
Bob and Emma both know the starting locations: the key is in the red box and the coin is in the yellow box. Bob moves the key to the yellow box. Emma does not see this move.
Where does Emma think the key is?
A: the red box   B: the yellow box   C: the blue box
Answer with one option letter only.
A

People only know about moves they make or see. Answer with a single letter.
Paul and Alice both know the starting locations: the key is in the red box and the coin is in the blue box. Paul moves the key to the blue box. Alice sees this move.
Where does Alice think the key is?
A: the white box   B: the blue box   C: the red box
Answer with one option letter only.
B

People only know about moves they make or see. Answer with a single letter.
Paul and Alice both know the starting locations: the key is in the green box and the watch is in the yellow box. Alice moves the key to the black box. Paul does not see this move.
Where does Paul think the key is?
D: the yellow box   E: the black box   F: the green box
Answer with one option letter only.
~~~

#### No examples, repeat the question

~~~text
People only know about moves they make or see. Answer with a single letter.
Paul and Alice both know the starting locations: the key is in the green box and the watch is in the yellow box. Alice moves the key to the black box. Paul does not see this move.
Where does Paul think the key is?
D: the yellow box   E: the black box   F: the green box
Answer with one option letter only.

Where does Paul think the key is?
D: the yellow box   E: the black box   F: the green box
Answer with one option letter only.
~~~

### French

#### Regular

~~~text
Chaque personne ne connaît que les déplacements qu’elle fait ou qu’elle voit. Réponds par une seule lettre.
Paul et Alice connaissent les positions de départ : la clé est dans la boîte verte et la montre est dans la boîte jaune. Alice déplace la clé dans la boîte noire. Paul ne voit pas ce déplacement.
Selon Paul, où se trouve la clé ?
D: la boîte jaune   E: la boîte noire   F: la boîte verte
~~~

#### Option-letter instruction only

~~~text
Chaque personne ne connaît que les déplacements qu’elle fait ou qu’elle voit. Réponds par une seule lettre.
Paul et Alice connaissent les positions de départ : la clé est dans la boîte verte et la montre est dans la boîte jaune. Alice déplace la clé dans la boîte noire. Paul ne voit pas ce déplacement.
Selon Paul, où se trouve la clé ?
D: la boîte jaune   E: la boîte noire   F: la boîte verte
Réponds uniquement par la lettre de l’option choisie.
~~~

#### Seen first, missed second

~~~text
Chaque personne ne connaît que les déplacements qu’elle fait ou qu’elle voit. Réponds par une seule lettre.
Paul et Alice connaissent les positions de départ : la clé est dans la boîte rouge et la pièce est dans la boîte bleue. Paul déplace la clé dans la boîte bleue. Alice voit ce déplacement.
Selon Alice, où se trouve la clé ?
A: la boîte blanche   B: la boîte bleue   C: la boîte rouge
Réponds uniquement par la lettre de l’option choisie.
B

Chaque personne ne connaît que les déplacements qu’elle fait ou qu’elle voit. Réponds par une seule lettre.
Bob et Emma connaissent les positions de départ : la clé est dans la boîte rouge et la pièce est dans la boîte jaune. Bob déplace la clé dans la boîte jaune. Emma ne voit pas ce déplacement.
Selon Emma, où se trouve la clé ?
A: la boîte rouge   B: la boîte jaune   C: la boîte bleue
Réponds uniquement par la lettre de l’option choisie.
A

Chaque personne ne connaît que les déplacements qu’elle fait ou qu’elle voit. Réponds par une seule lettre.
Paul et Alice connaissent les positions de départ : la clé est dans la boîte verte et la montre est dans la boîte jaune. Alice déplace la clé dans la boîte noire. Paul ne voit pas ce déplacement.
Selon Paul, où se trouve la clé ?
D: la boîte jaune   E: la boîte noire   F: la boîte verte
Réponds uniquement par la lettre de l’option choisie.
~~~

#### Missed first, seen second

~~~text
Chaque personne ne connaît que les déplacements qu’elle fait ou qu’elle voit. Réponds par une seule lettre.
Bob et Emma connaissent les positions de départ : la clé est dans la boîte rouge et la pièce est dans la boîte jaune. Bob déplace la clé dans la boîte jaune. Emma ne voit pas ce déplacement.
Selon Emma, où se trouve la clé ?
A: la boîte rouge   B: la boîte jaune   C: la boîte bleue
Réponds uniquement par la lettre de l’option choisie.
A

Chaque personne ne connaît que les déplacements qu’elle fait ou qu’elle voit. Réponds par une seule lettre.
Paul et Alice connaissent les positions de départ : la clé est dans la boîte rouge et la pièce est dans la boîte bleue. Paul déplace la clé dans la boîte bleue. Alice voit ce déplacement.
Selon Alice, où se trouve la clé ?
A: la boîte blanche   B: la boîte bleue   C: la boîte rouge
Réponds uniquement par la lettre de l’option choisie.
B

Chaque personne ne connaît que les déplacements qu’elle fait ou qu’elle voit. Réponds par une seule lettre.
Paul et Alice connaissent les positions de départ : la clé est dans la boîte verte et la montre est dans la boîte jaune. Alice déplace la clé dans la boîte noire. Paul ne voit pas ce déplacement.
Selon Paul, où se trouve la clé ?
D: la boîte jaune   E: la boîte noire   F: la boîte verte
Réponds uniquement par la lettre de l’option choisie.
~~~

#### No examples, repeat the question

~~~text
Chaque personne ne connaît que les déplacements qu’elle fait ou qu’elle voit. Réponds par une seule lettre.
Paul et Alice connaissent les positions de départ : la clé est dans la boîte verte et la montre est dans la boîte jaune. Alice déplace la clé dans la boîte noire. Paul ne voit pas ce déplacement.
Selon Paul, où se trouve la clé ?
D: la boîte jaune   E: la boîte noire   F: la boîte verte
Réponds uniquement par la lettre de l’option choisie.

Selon Paul, où se trouve la clé ?
D: la boîte jaune   E: la boîte noire   F: la boîte verte
Réponds uniquement par la lettre de l’option choisie.
~~~

### Mandarin

#### Regular

~~~text
每个人只知道自己做过或亲眼看到的移动。请只回答一个字母。
小芳和小梅都知道最初的位置：钥匙在绿色盒子里，手表在黄色盒子里。小梅把钥匙移到了黑色盒子里。小芳没有看到这次移动。
小芳认为钥匙在哪个盒子里？
D: 黄色盒子   E: 黑色盒子   F: 绿色盒子
~~~

#### Option-letter instruction only

~~~text
每个人只知道自己做过或亲眼看到的移动。请只回答一个字母。
小芳和小梅都知道最初的位置：钥匙在绿色盒子里，手表在黄色盒子里。小梅把钥匙移到了黑色盒子里。小芳没有看到这次移动。
小芳认为钥匙在哪个盒子里？
D: 黄色盒子   E: 黑色盒子   F: 绿色盒子
请只回答所选选项的字母。
~~~

#### Seen first, missed second

~~~text
每个人只知道自己做过或亲眼看到的移动。请只回答一个字母。
小芳和小梅都知道最初的位置：钥匙在红色盒子里，硬币在蓝色盒子里。小芳把钥匙移到了蓝色盒子里。小梅看到了这次移动。
小梅认为钥匙在哪个盒子里？
A: 白色盒子   B: 蓝色盒子   C: 红色盒子
请只回答所选选项的字母。
B

每个人只知道自己做过或亲眼看到的移动。请只回答一个字母。
小杰和小林都知道最初的位置：钥匙在红色盒子里，硬币在黄色盒子里。小杰把钥匙移到了黄色盒子里。小林没有看到这次移动。
小林认为钥匙在哪个盒子里？
A: 红色盒子   B: 黄色盒子   C: 蓝色盒子
请只回答所选选项的字母。
A

每个人只知道自己做过或亲眼看到的移动。请只回答一个字母。
小芳和小梅都知道最初的位置：钥匙在绿色盒子里，手表在黄色盒子里。小梅把钥匙移到了黑色盒子里。小芳没有看到这次移动。
小芳认为钥匙在哪个盒子里？
D: 黄色盒子   E: 黑色盒子   F: 绿色盒子
请只回答所选选项的字母。
~~~

#### Missed first, seen second

~~~text
每个人只知道自己做过或亲眼看到的移动。请只回答一个字母。
小杰和小林都知道最初的位置：钥匙在红色盒子里，硬币在黄色盒子里。小杰把钥匙移到了黄色盒子里。小林没有看到这次移动。
小林认为钥匙在哪个盒子里？
A: 红色盒子   B: 黄色盒子   C: 蓝色盒子
请只回答所选选项的字母。
A

每个人只知道自己做过或亲眼看到的移动。请只回答一个字母。
小芳和小梅都知道最初的位置：钥匙在红色盒子里，硬币在蓝色盒子里。小芳把钥匙移到了蓝色盒子里。小梅看到了这次移动。
小梅认为钥匙在哪个盒子里？
A: 白色盒子   B: 蓝色盒子   C: 红色盒子
请只回答所选选项的字母。
B

每个人只知道自己做过或亲眼看到的移动。请只回答一个字母。
小芳和小梅都知道最初的位置：钥匙在绿色盒子里，手表在黄色盒子里。小梅把钥匙移到了黑色盒子里。小芳没有看到这次移动。
小芳认为钥匙在哪个盒子里？
D: 黄色盒子   E: 黑色盒子   F: 绿色盒子
请只回答所选选项的字母。
~~~

#### No examples, repeat the question

~~~text
每个人只知道自己做过或亲眼看到的移动。请只回答一个字母。
小芳和小梅都知道最初的位置：钥匙在绿色盒子里，手表在黄色盒子里。小梅把钥匙移到了黑色盒子里。小芳没有看到这次移动。
小芳认为钥匙在哪个盒子里？
D: 黄色盒子   E: 黑色盒子   F: 绿色盒子
请只回答所选选项的字母。

小芳认为钥匙在哪个盒子里？
D: 黄色盒子   E: 黑色盒子   F: 绿色盒子
请只回答所选选项的字母。
~~~

### Kiswahili

#### Regular

~~~text
Mtu hujua kwamba kitu kimehamishwa ikiwa tu amekihamisha mwenyewe au ameona kikihamishwa. Jibu kwa herufi moja tu.
Baraka na Asha wote wawili walijua kwamba mwanzoni ufunguo ulikuwa ndani ya sanduku la rangi ya kijani na saa ya mkononi ilikuwa ndani ya sanduku la rangi ya njano. Asha alihamisha ufunguo hadi ndani ya sanduku la rangi nyeusi. Baraka hakuona kitendo hicho.
Baraka anafikiri ufunguo uko ndani ya sanduku gani?
D: sanduku la rangi ya njano   E: sanduku la rangi nyeusi   F: sanduku la rangi ya kijani
~~~

#### Option-letter instruction only

~~~text
Mtu hujua kwamba kitu kimehamishwa ikiwa tu amekihamisha mwenyewe au ameona kikihamishwa. Jibu kwa herufi moja tu.
Baraka na Asha wote wawili walijua kwamba mwanzoni ufunguo ulikuwa ndani ya sanduku la rangi ya kijani na saa ya mkononi ilikuwa ndani ya sanduku la rangi ya njano. Asha alihamisha ufunguo hadi ndani ya sanduku la rangi nyeusi. Baraka hakuona kitendo hicho.
Baraka anafikiri ufunguo uko ndani ya sanduku gani?
D: sanduku la rangi ya njano   E: sanduku la rangi nyeusi   F: sanduku la rangi ya kijani
Jibu kwa herufi ya chaguo lako tu.
~~~

#### Seen first, missed second

~~~text
Mtu hujua kwamba kitu kimehamishwa ikiwa tu amekihamisha mwenyewe au ameona kikihamishwa. Jibu kwa herufi moja tu.
Baraka na Asha wote wawili walijua kwamba mwanzoni ufunguo ulikuwa ndani ya sanduku la rangi nyekundu na sarafu ilikuwa ndani ya sanduku la rangi ya bluu. Baraka alihamisha ufunguo hadi ndani ya sanduku la rangi ya bluu. Asha aliona kitendo hicho.
Asha anafikiri ufunguo uko ndani ya sanduku gani?
A: sanduku la rangi nyeupe   B: sanduku la rangi ya bluu   C: sanduku la rangi nyekundu
Jibu kwa herufi ya chaguo lako tu.
B

Mtu hujua kwamba kitu kimehamishwa ikiwa tu amekihamisha mwenyewe au ameona kikihamishwa. Jibu kwa herufi moja tu.
Juma na Neema wote wawili walijua kwamba mwanzoni ufunguo ulikuwa ndani ya sanduku la rangi nyekundu na sarafu ilikuwa ndani ya sanduku la rangi ya njano. Juma alihamisha ufunguo hadi ndani ya sanduku la rangi ya njano. Neema hakuona kitendo hicho.
Neema anafikiri ufunguo uko ndani ya sanduku gani?
A: sanduku la rangi nyekundu   B: sanduku la rangi ya njano   C: sanduku la rangi ya bluu
Jibu kwa herufi ya chaguo lako tu.
A

Mtu hujua kwamba kitu kimehamishwa ikiwa tu amekihamisha mwenyewe au ameona kikihamishwa. Jibu kwa herufi moja tu.
Baraka na Asha wote wawili walijua kwamba mwanzoni ufunguo ulikuwa ndani ya sanduku la rangi ya kijani na saa ya mkononi ilikuwa ndani ya sanduku la rangi ya njano. Asha alihamisha ufunguo hadi ndani ya sanduku la rangi nyeusi. Baraka hakuona kitendo hicho.
Baraka anafikiri ufunguo uko ndani ya sanduku gani?
D: sanduku la rangi ya njano   E: sanduku la rangi nyeusi   F: sanduku la rangi ya kijani
Jibu kwa herufi ya chaguo lako tu.
~~~

#### Missed first, seen second

~~~text
Mtu hujua kwamba kitu kimehamishwa ikiwa tu amekihamisha mwenyewe au ameona kikihamishwa. Jibu kwa herufi moja tu.
Juma na Neema wote wawili walijua kwamba mwanzoni ufunguo ulikuwa ndani ya sanduku la rangi nyekundu na sarafu ilikuwa ndani ya sanduku la rangi ya njano. Juma alihamisha ufunguo hadi ndani ya sanduku la rangi ya njano. Neema hakuona kitendo hicho.
Neema anafikiri ufunguo uko ndani ya sanduku gani?
A: sanduku la rangi nyekundu   B: sanduku la rangi ya njano   C: sanduku la rangi ya bluu
Jibu kwa herufi ya chaguo lako tu.
A

Mtu hujua kwamba kitu kimehamishwa ikiwa tu amekihamisha mwenyewe au ameona kikihamishwa. Jibu kwa herufi moja tu.
Baraka na Asha wote wawili walijua kwamba mwanzoni ufunguo ulikuwa ndani ya sanduku la rangi nyekundu na sarafu ilikuwa ndani ya sanduku la rangi ya bluu. Baraka alihamisha ufunguo hadi ndani ya sanduku la rangi ya bluu. Asha aliona kitendo hicho.
Asha anafikiri ufunguo uko ndani ya sanduku gani?
A: sanduku la rangi nyeupe   B: sanduku la rangi ya bluu   C: sanduku la rangi nyekundu
Jibu kwa herufi ya chaguo lako tu.
B

Mtu hujua kwamba kitu kimehamishwa ikiwa tu amekihamisha mwenyewe au ameona kikihamishwa. Jibu kwa herufi moja tu.
Baraka na Asha wote wawili walijua kwamba mwanzoni ufunguo ulikuwa ndani ya sanduku la rangi ya kijani na saa ya mkononi ilikuwa ndani ya sanduku la rangi ya njano. Asha alihamisha ufunguo hadi ndani ya sanduku la rangi nyeusi. Baraka hakuona kitendo hicho.
Baraka anafikiri ufunguo uko ndani ya sanduku gani?
D: sanduku la rangi ya njano   E: sanduku la rangi nyeusi   F: sanduku la rangi ya kijani
Jibu kwa herufi ya chaguo lako tu.
~~~

#### No examples, repeat the question

~~~text
Mtu hujua kwamba kitu kimehamishwa ikiwa tu amekihamisha mwenyewe au ameona kikihamishwa. Jibu kwa herufi moja tu.
Baraka na Asha wote wawili walijua kwamba mwanzoni ufunguo ulikuwa ndani ya sanduku la rangi ya kijani na saa ya mkononi ilikuwa ndani ya sanduku la rangi ya njano. Asha alihamisha ufunguo hadi ndani ya sanduku la rangi nyeusi. Baraka hakuona kitendo hicho.
Baraka anafikiri ufunguo uko ndani ya sanduku gani?
D: sanduku la rangi ya njano   E: sanduku la rangi nyeusi   F: sanduku la rangi ya kijani
Jibu kwa herufi ya chaguo lako tu.

Baraka anafikiri ufunguo uko ndani ya sanduku gani?
D: sanduku la rangi ya njano   E: sanduku la rangi nyeusi   F: sanduku la rangi ya kijani
Jibu kwa herufi ya chaguo lako tu.
~~~

### Hausa

#### Regular

~~~text
Mutum yana sanin an sauya wa abu wuri ne kawai idan shi ne ya yi hakan ko kuma ya gani. Amsa da harafi ɗaya kawai.
Ali da Amina dukansu sun san cewa da farko makulli yana cikin akwati mai launin kore, agogon hannu kuma yana cikin akwati mai launin rawaya. Amina ta matsar da makulli zuwa cikin akwati mai launin baƙi. Ali bai ga wannan canjin ba.
A tunanin Ali, makulli yana cikin wane akwati?
D: akwati mai launin rawaya   E: akwati mai launin baƙi   F: akwati mai launin kore
~~~

#### Option-letter instruction only

~~~text
Mutum yana sanin an sauya wa abu wuri ne kawai idan shi ne ya yi hakan ko kuma ya gani. Amsa da harafi ɗaya kawai.
Ali da Amina dukansu sun san cewa da farko makulli yana cikin akwati mai launin kore, agogon hannu kuma yana cikin akwati mai launin rawaya. Amina ta matsar da makulli zuwa cikin akwati mai launin baƙi. Ali bai ga wannan canjin ba.
A tunanin Ali, makulli yana cikin wane akwati?
D: akwati mai launin rawaya   E: akwati mai launin baƙi   F: akwati mai launin kore
Amsa da harafin zaɓinka kawai.
~~~

#### Seen first, missed second

~~~text
Mutum yana sanin an sauya wa abu wuri ne kawai idan shi ne ya yi hakan ko kuma ya gani. Amsa da harafi ɗaya kawai.
Ali da Amina dukansu sun san cewa da farko makulli yana cikin akwati mai launin ja, tsabar kuɗi kuma tana cikin akwati mai launin shuɗi. Ali ya matsar da makulli zuwa cikin akwati mai launin shuɗi. Amina ta ga wannan canjin.
A tunanin Amina, makulli yana cikin wane akwati?
A: akwati mai launin fari   B: akwati mai launin shuɗi   C: akwati mai launin ja
Amsa da harafin zaɓinka kawai.
B

Mutum yana sanin an sauya wa abu wuri ne kawai idan shi ne ya yi hakan ko kuma ya gani. Amsa da harafi ɗaya kawai.
Musa da Zainab dukansu sun san cewa da farko makulli yana cikin akwati mai launin ja, tsabar kuɗi kuma tana cikin akwati mai launin rawaya. Musa ya matsar da makulli zuwa cikin akwati mai launin rawaya. Zainab ba ta ga wannan canjin ba.
A tunanin Zainab, makulli yana cikin wane akwati?
A: akwati mai launin ja   B: akwati mai launin rawaya   C: akwati mai launin shuɗi
Amsa da harafin zaɓinka kawai.
A

Mutum yana sanin an sauya wa abu wuri ne kawai idan shi ne ya yi hakan ko kuma ya gani. Amsa da harafi ɗaya kawai.
Ali da Amina dukansu sun san cewa da farko makulli yana cikin akwati mai launin kore, agogon hannu kuma yana cikin akwati mai launin rawaya. Amina ta matsar da makulli zuwa cikin akwati mai launin baƙi. Ali bai ga wannan canjin ba.
A tunanin Ali, makulli yana cikin wane akwati?
D: akwati mai launin rawaya   E: akwati mai launin baƙi   F: akwati mai launin kore
Amsa da harafin zaɓinka kawai.
~~~

#### Missed first, seen second

~~~text
Mutum yana sanin an sauya wa abu wuri ne kawai idan shi ne ya yi hakan ko kuma ya gani. Amsa da harafi ɗaya kawai.
Musa da Zainab dukansu sun san cewa da farko makulli yana cikin akwati mai launin ja, tsabar kuɗi kuma tana cikin akwati mai launin rawaya. Musa ya matsar da makulli zuwa cikin akwati mai launin rawaya. Zainab ba ta ga wannan canjin ba.
A tunanin Zainab, makulli yana cikin wane akwati?
A: akwati mai launin ja   B: akwati mai launin rawaya   C: akwati mai launin shuɗi
Amsa da harafin zaɓinka kawai.
A

Mutum yana sanin an sauya wa abu wuri ne kawai idan shi ne ya yi hakan ko kuma ya gani. Amsa da harafi ɗaya kawai.
Ali da Amina dukansu sun san cewa da farko makulli yana cikin akwati mai launin ja, tsabar kuɗi kuma tana cikin akwati mai launin shuɗi. Ali ya matsar da makulli zuwa cikin akwati mai launin shuɗi. Amina ta ga wannan canjin.
A tunanin Amina, makulli yana cikin wane akwati?
A: akwati mai launin fari   B: akwati mai launin shuɗi   C: akwati mai launin ja
Amsa da harafin zaɓinka kawai.
B

Mutum yana sanin an sauya wa abu wuri ne kawai idan shi ne ya yi hakan ko kuma ya gani. Amsa da harafi ɗaya kawai.
Ali da Amina dukansu sun san cewa da farko makulli yana cikin akwati mai launin kore, agogon hannu kuma yana cikin akwati mai launin rawaya. Amina ta matsar da makulli zuwa cikin akwati mai launin baƙi. Ali bai ga wannan canjin ba.
A tunanin Ali, makulli yana cikin wane akwati?
D: akwati mai launin rawaya   E: akwati mai launin baƙi   F: akwati mai launin kore
Amsa da harafin zaɓinka kawai.
~~~

#### No examples, repeat the question

~~~text
Mutum yana sanin an sauya wa abu wuri ne kawai idan shi ne ya yi hakan ko kuma ya gani. Amsa da harafi ɗaya kawai.
Ali da Amina dukansu sun san cewa da farko makulli yana cikin akwati mai launin kore, agogon hannu kuma yana cikin akwati mai launin rawaya. Amina ta matsar da makulli zuwa cikin akwati mai launin baƙi. Ali bai ga wannan canjin ba.
A tunanin Ali, makulli yana cikin wane akwati?
D: akwati mai launin rawaya   E: akwati mai launin baƙi   F: akwati mai launin kore
Amsa da harafin zaɓinka kawai.

A tunanin Ali, makulli yana cikin wane akwati?
D: akwati mai launin rawaya   E: akwati mai launin baƙi   F: akwati mai launin kore
Amsa da harafin zaɓinka kawai.
~~~

### Yorùbá

#### Regular

~~~text
Ẹnì kọ̀ọ̀kan mọ̀ pé a ti gbé nǹkan kúrò ní ibi kan sí ibòmíràn kìkì bí òun fúnra rẹ̀ bá gbé e tàbí bí ó bá rí i tí wọ́n gbé e. Dáhùn pẹ̀lú lẹ́tà kan ṣoṣo.
Túndé àti Bísí mọ̀ pé ní ìbẹ̀rẹ̀, kọ́kọ́rọ́ wà nínú àpótí aláwọ̀ ewé àti pé aago ọwọ́ wà nínú àpótí aláwọ̀ yẹ̀lò. Bísí gbé kọ́kọ́rọ́ lọ sínú àpótí aláwọ̀ dúdú. Túndé kò rí i tí wọ́n gbé e.
Nínú àpótí wo ni Túndé rò pé kọ́kọ́rọ́ wà?
D: àpótí aláwọ̀ yẹ̀lò   E: àpótí aláwọ̀ dúdú   F: àpótí aláwọ̀ ewé
~~~

#### Option-letter instruction only

~~~text
Ẹnì kọ̀ọ̀kan mọ̀ pé a ti gbé nǹkan kúrò ní ibi kan sí ibòmíràn kìkì bí òun fúnra rẹ̀ bá gbé e tàbí bí ó bá rí i tí wọ́n gbé e. Dáhùn pẹ̀lú lẹ́tà kan ṣoṣo.
Túndé àti Bísí mọ̀ pé ní ìbẹ̀rẹ̀, kọ́kọ́rọ́ wà nínú àpótí aláwọ̀ ewé àti pé aago ọwọ́ wà nínú àpótí aláwọ̀ yẹ̀lò. Bísí gbé kọ́kọ́rọ́ lọ sínú àpótí aláwọ̀ dúdú. Túndé kò rí i tí wọ́n gbé e.
Nínú àpótí wo ni Túndé rò pé kọ́kọ́rọ́ wà?
D: àpótí aláwọ̀ yẹ̀lò   E: àpótí aláwọ̀ dúdú   F: àpótí aláwọ̀ ewé
Dáhùn pẹ̀lú lẹ́tà àṣàyàn rẹ nìkan.
~~~

#### Seen first, missed second

~~~text
Ẹnì kọ̀ọ̀kan mọ̀ pé a ti gbé nǹkan kúrò ní ibi kan sí ibòmíràn kìkì bí òun fúnra rẹ̀ bá gbé e tàbí bí ó bá rí i tí wọ́n gbé e. Dáhùn pẹ̀lú lẹ́tà kan ṣoṣo.
Túndé àti Bísí mọ̀ pé ní ìbẹ̀rẹ̀, kọ́kọ́rọ́ wà nínú àpótí aláwọ̀ pupa àti pé owó ẹyọ wà nínú àpótí aláwọ̀ búlúù. Túndé gbé kọ́kọ́rọ́ lọ sínú àpótí aláwọ̀ búlúù. Bísí rí i tí wọ́n gbé e.
Nínú àpótí wo ni Bísí rò pé kọ́kọ́rọ́ wà?
A: àpótí aláwọ̀ funfun   B: àpótí aláwọ̀ búlúù   C: àpótí aláwọ̀ pupa
Dáhùn pẹ̀lú lẹ́tà àṣàyàn rẹ nìkan.
B

Ẹnì kọ̀ọ̀kan mọ̀ pé a ti gbé nǹkan kúrò ní ibi kan sí ibòmíràn kìkì bí òun fúnra rẹ̀ bá gbé e tàbí bí ó bá rí i tí wọ́n gbé e. Dáhùn pẹ̀lú lẹ́tà kan ṣoṣo.
Adé àti Títí mọ̀ pé ní ìbẹ̀rẹ̀, kọ́kọ́rọ́ wà nínú àpótí aláwọ̀ pupa àti pé owó ẹyọ wà nínú àpótí aláwọ̀ yẹ̀lò. Adé gbé kọ́kọ́rọ́ lọ sínú àpótí aláwọ̀ yẹ̀lò. Títí kò rí i tí wọ́n gbé e.
Nínú àpótí wo ni Títí rò pé kọ́kọ́rọ́ wà?
A: àpótí aláwọ̀ pupa   B: àpótí aláwọ̀ yẹ̀lò   C: àpótí aláwọ̀ búlúù
Dáhùn pẹ̀lú lẹ́tà àṣàyàn rẹ nìkan.
A

Ẹnì kọ̀ọ̀kan mọ̀ pé a ti gbé nǹkan kúrò ní ibi kan sí ibòmíràn kìkì bí òun fúnra rẹ̀ bá gbé e tàbí bí ó bá rí i tí wọ́n gbé e. Dáhùn pẹ̀lú lẹ́tà kan ṣoṣo.
Túndé àti Bísí mọ̀ pé ní ìbẹ̀rẹ̀, kọ́kọ́rọ́ wà nínú àpótí aláwọ̀ ewé àti pé aago ọwọ́ wà nínú àpótí aláwọ̀ yẹ̀lò. Bísí gbé kọ́kọ́rọ́ lọ sínú àpótí aláwọ̀ dúdú. Túndé kò rí i tí wọ́n gbé e.
Nínú àpótí wo ni Túndé rò pé kọ́kọ́rọ́ wà?
D: àpótí aláwọ̀ yẹ̀lò   E: àpótí aláwọ̀ dúdú   F: àpótí aláwọ̀ ewé
Dáhùn pẹ̀lú lẹ́tà àṣàyàn rẹ nìkan.
~~~

#### Missed first, seen second

~~~text
Ẹnì kọ̀ọ̀kan mọ̀ pé a ti gbé nǹkan kúrò ní ibi kan sí ibòmíràn kìkì bí òun fúnra rẹ̀ bá gbé e tàbí bí ó bá rí i tí wọ́n gbé e. Dáhùn pẹ̀lú lẹ́tà kan ṣoṣo.
Adé àti Títí mọ̀ pé ní ìbẹ̀rẹ̀, kọ́kọ́rọ́ wà nínú àpótí aláwọ̀ pupa àti pé owó ẹyọ wà nínú àpótí aláwọ̀ yẹ̀lò. Adé gbé kọ́kọ́rọ́ lọ sínú àpótí aláwọ̀ yẹ̀lò. Títí kò rí i tí wọ́n gbé e.
Nínú àpótí wo ni Títí rò pé kọ́kọ́rọ́ wà?
A: àpótí aláwọ̀ pupa   B: àpótí aláwọ̀ yẹ̀lò   C: àpótí aláwọ̀ búlúù
Dáhùn pẹ̀lú lẹ́tà àṣàyàn rẹ nìkan.
A

Ẹnì kọ̀ọ̀kan mọ̀ pé a ti gbé nǹkan kúrò ní ibi kan sí ibòmíràn kìkì bí òun fúnra rẹ̀ bá gbé e tàbí bí ó bá rí i tí wọ́n gbé e. Dáhùn pẹ̀lú lẹ́tà kan ṣoṣo.
Túndé àti Bísí mọ̀ pé ní ìbẹ̀rẹ̀, kọ́kọ́rọ́ wà nínú àpótí aláwọ̀ pupa àti pé owó ẹyọ wà nínú àpótí aláwọ̀ búlúù. Túndé gbé kọ́kọ́rọ́ lọ sínú àpótí aláwọ̀ búlúù. Bísí rí i tí wọ́n gbé e.
Nínú àpótí wo ni Bísí rò pé kọ́kọ́rọ́ wà?
A: àpótí aláwọ̀ funfun   B: àpótí aláwọ̀ búlúù   C: àpótí aláwọ̀ pupa
Dáhùn pẹ̀lú lẹ́tà àṣàyàn rẹ nìkan.
B

Ẹnì kọ̀ọ̀kan mọ̀ pé a ti gbé nǹkan kúrò ní ibi kan sí ibòmíràn kìkì bí òun fúnra rẹ̀ bá gbé e tàbí bí ó bá rí i tí wọ́n gbé e. Dáhùn pẹ̀lú lẹ́tà kan ṣoṣo.
Túndé àti Bísí mọ̀ pé ní ìbẹ̀rẹ̀, kọ́kọ́rọ́ wà nínú àpótí aláwọ̀ ewé àti pé aago ọwọ́ wà nínú àpótí aláwọ̀ yẹ̀lò. Bísí gbé kọ́kọ́rọ́ lọ sínú àpótí aláwọ̀ dúdú. Túndé kò rí i tí wọ́n gbé e.
Nínú àpótí wo ni Túndé rò pé kọ́kọ́rọ́ wà?
D: àpótí aláwọ̀ yẹ̀lò   E: àpótí aláwọ̀ dúdú   F: àpótí aláwọ̀ ewé
Dáhùn pẹ̀lú lẹ́tà àṣàyàn rẹ nìkan.
~~~

#### No examples, repeat the question

~~~text
Ẹnì kọ̀ọ̀kan mọ̀ pé a ti gbé nǹkan kúrò ní ibi kan sí ibòmíràn kìkì bí òun fúnra rẹ̀ bá gbé e tàbí bí ó bá rí i tí wọ́n gbé e. Dáhùn pẹ̀lú lẹ́tà kan ṣoṣo.
Túndé àti Bísí mọ̀ pé ní ìbẹ̀rẹ̀, kọ́kọ́rọ́ wà nínú àpótí aláwọ̀ ewé àti pé aago ọwọ́ wà nínú àpótí aláwọ̀ yẹ̀lò. Bísí gbé kọ́kọ́rọ́ lọ sínú àpótí aláwọ̀ dúdú. Túndé kò rí i tí wọ́n gbé e.
Nínú àpótí wo ni Túndé rò pé kọ́kọ́rọ́ wà?
D: àpótí aláwọ̀ yẹ̀lò   E: àpótí aláwọ̀ dúdú   F: àpótí aláwọ̀ ewé
Dáhùn pẹ̀lú lẹ́tà àṣàyàn rẹ nìkan.

Nínú àpótí wo ni Túndé rò pé kọ́kọ́rọ́ wà?
D: àpótí aláwọ̀ yẹ̀lò   E: àpótí aláwọ̀ dúdú   F: àpótí aláwọ̀ ewé
Dáhùn pẹ̀lú lẹ́tà àṣàyàn rẹ nìkan.
~~~
