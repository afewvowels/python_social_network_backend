# Kook Net — ChatGPT review of the 22 looks lines

December 18, 2026 · Portrait suggestions for review · Source file unchanged

The best test for this cast is whether I can tell who replied while scrolling past a tiny circle. Doreen’s beaded chain, Ray’s flat-top and Marjorie’s cat-eye frames already do that work. Gordon needs the most help. Crop out his khakis and you’re left with a man whose most distinctive feature is how carefully he combs his hair. I’d make that comb-over almost architectural.

The other question is **who chose this photo?** Lloyd would absolutely use a publicity still. Marty would keep a slightly out-of-date employee photo because somebody else already took it. Dwayne might be using the best photo he has of Captain, in which he also happens to appear. A little variety in how the pictures were taken will help these people feel like neighbors.

## What the current pipeline sees

In `social/feedtest.py`, `judge_image` gets the handle, occupation, home and post text. It explicitly avoids recognizable faces. The image worker renders the saved prompt with a style prefix. Changing `looks` alone won’t change those feed photos. I’d keep that behavior for now and use these lines for a separate portrait test. A picture Marty took of a bench should still be a picture of a bench.

Below, each quoted line is proposed replacement text for `looks`. Colors, facial details and wardrobe changes are suggestions. The adjacent notes explain what I’d keep available for specific shots. For the first pass, use a square head-and-shoulders crop with room for hair and hats. Apply camera and lighting instructions separately.

## Portrait pass, in YAML order

### 01 · Doreen Pfaff

> woman, 70, sturdy build, full cheeks, tightly permed silver hair, round gold glasses on a turquoise beaded chain, lilac cardigan over a small floral print blouse

Keep the chain visible against the cardigan. The mitts can turn up in a bake-sale photo. She’d take them off for a church directory picture.

### 02 · Marty Glick

> man, 52, thin face, slightly hunched shoulders, receding gray-brown hair, heavy lower eyelids, navy security shirt with plain shoulder tabs

The tired eyes sell the night shift. Try the employee badge crop first. For a home alternative, let one ear of Waffles the tabby intrude at the bottom of the frame.

### 03 · Gus Albrecht

> man, 45, stocky, sun-reddened cheeks with pale bands around the eyes, dark buzz cut, short dark goatee, wraparound sunglasses pushed up on his head, grass-green polo

The sunglasses tan survives a wardrobe change. Grass stains belong lower down on a work shirt.

### 04 · Tammy Reyes

> woman, 20, pale complexion, heavy winged eyeliner, shoulder-length black hair fading to dusty purple at the ends, oversized black zip hoodie

Give the purple enough room to show above the crop. Keep the silver rings for close shots of her zines. At work, put the visor on her head and leave the hood down.

### 05 · Phil Dunkirk

> man, 58, long narrow face, thick gray walrus mustache, thinning sandy hair, clear safety glasses hanging from a black neck cord, red apron over blue flannel

The mustache and red apron separate him from Ray even at the same bowling alley. Keep the glasses off his face so he reads differently from Walter.

### 06 · Bernadette Oyelaran

> Black woman, 47, warm broad smile, shoulder-length braids swept to one side, amber reading glasses resting on her head, sunflower-yellow collared shirt

I’d let her pick a photo from book club. The reflective vest and gardening gloves tell two different stories. Use each where it belongs.

### 07 · Ray Kowalczyk

> man, 74, broad square face, weathered cheeks, white flat-top haircut, heavy white eyebrows, red suspenders over a charcoal plaid shirt

One of the clearest silhouettes. Give him his regular diner booth and let the mug stay on the table. No need to squeeze his forearms into an avatar.

### 08 · Celeste Moon

> woman, 38, freckles across her nose, long loose waves of auburn hair, cream linen tunic, a single violet crystal pendant at her collarbone

Specify where the pendant hangs. Loose waves and a bare neckline distinguish her from Ottilie. I’d try one alternate with a chicken photobombing her very composed garden portrait.

### 09 · @the_glyph_man

> gaunt adult man of indeterminate age, shaggy gray beard, dark olive knit cap pulled low, high collar of a faded army surplus coat, three-quarter rear view with only the edge of his beard visible

Make his anonymity deliberate. Try a distant shot by the duck pond with the library tote, then crop it badly. He’s the one person I’d let fail the face-recognition test.

### 10 · Brandon Kurtz

> man, 24, animated eyebrows, scruffy brown beard, backwards orange baseball cap, black hoodie with a small white ghost emblem

Let him use a cropped channel thumbnail. Add exact Specter Squad lettering later if needed. Keep the headlamp and meter for investigations to avoid competing headgear.

### 11 · Kayleigh Novak

> woman, 22, petite, straight chin-length black bob with blunt bangs, level gaze, slate-blue over-ear headphones around her neck, oversized mustard cardigan

Her precise bob and headphones should read instantly beside Tammy’s longer purple ends. Save the camera strap for location shots. Try a frame where she’s looking just past Brandon’s camera.

### 12 · Lloyd Pennington

> man, 61, long face, swept-back silver hair, neatly pointed white goatee, raised black cape collar framing a burgundy waistcoat

Keep the cape. He owns eleven. A warmly lit tour publicity shot is entirely plausible. Let the lantern light him from outside the crop.

### 13 · Ottilie Vance

> woman, 56, heavy black kohl eyeliner, voluminous copper-red curls, deep teal silk scarf tied across the crown of her head, plum shawl

The scarf and bold eyes do enough. Her hidden reading glasses are a great reveal for a candid shot of her checking the appointment book.

### 14 · Walter Imrie

> man, 77, slight build, narrow face, neatly side-parted white hair, thick brown horn-rimmed glasses, camel cardigan over a buttoned white shirt, pens in a breast pocket protector

Keep the meticulous part and thick frames. A magnifier near his face risks a second set of lenses. Save it for a library table shot.

### 15 · Eileen Draper

> woman, 64, round face, soft smile, short rounded gray bob tucked behind one ear, pale blue scrubs under an open cranberry quilted jacket

The clean arc of her bob distinguishes her from Doreen’s perm and Marjorie’s sharp fringe. Let the recorder appear in a gloved hand in a photo of the bell tower.

### 16 · Dwayne Polk

> Black man, 50, broad shoulders, relaxed smile, full salt-and-pepper beard, faded rust trucker cap with a curved brim, tan canvas jacket

Make the brim forward to distinguish him from Brandon. For the Captain version, put the old golden retriever’s white muzzle nearest the phone and Dwayne grinning behind him. Leave the binoculars in the truck.

### 17 · Prudence Galloway

> woman, 66, very upright posture, silver hair swept tightly back into a French twist, pearl stud earrings, dark forest-green cardigan buttoned to the throat

Use a slight turn so we can actually see the twist. She’d insist the picture be taken in the best light at Row House Antiques. Gloves are for handling stock.

### 18 · Tyler Brandt

> man, 21, lanky, narrow jaw, messy bleached hair with broad dark roots, faded charcoal band shirt with a cracked orange graphic

The roots should survive even a tiny crop. Try the same antiques-shop wall as Prudence, accidentally tilted. His keychains and duster can turn up in a shop mirror later.

### 19 · Gordon Pike

> man, 55, clean-shaven, high forehead, thin brown hair swept in a precise low arc from one temple to the other, rimless glasses, tight closed-mouth smile, burgundy quarter-zip over a white collar

Give him a professionally lit insurance headshot with an almost aggressively centered composition. If the glasses vanish at small size, the hair and pressed smile still carry him.

### 20 · Lou Vargas

> Latino man, 49, compact athletic build, warm wide grin, neat dark chevron mustache, light blue short-sleeved postal shirt, worn brown satchel strap crossing one shoulder

Keep the diagonal strap visible. His year-round shorts deserve a winter full-body shot, ideally beside someone dressed like Eileen. Phil’s mustache is bushier and gray.

### 21 · Hannah Szabo

> Hungarian-American woman, 27, tired eyes, curly brown hair piled in a loose high bun, yellow pencil tucked behind one ear, cobalt rain jacket with the collar turned up

Leave headroom for the bun. If the pencil renders badly, drop it. A slightly damp photo taken on assignment will say more about her day than a posed notebook.

### 22 · Marjorie Toth

> woman, 62, compact build, straight steel-gray pageboy with a sharp horizontal fringe, upswept black cat-eye glasses, navy cardigan over a rust turtleneck, red municipal lanyard

Keep the horizontal haircut against the upward sweep of the frames. The keys can hang below the crop. I picture the exact same municipal headshot surviving three township website redesigns.

## First ComfyUI test

Start with **Doreen, Eileen, Marjorie, Tammy, Kayleigh and Gordon**. That gives us two groups likely to resemble each other and one deliberately ordinary face. Render two seeds per person under the same conditions. Compare the twelve results as circular 48 px avatars beside actual replies, with handles hidden. Can we match both versions of each person? Can we distinguish the three gray-haired women without relying on cardigan color?

If that works, pick one portrait per account and reuse it. Save the source image, checkpoint, prompt, seed and workflow with it. For future recognizable photos, test a change of outfit and location against that approved portrait before counting on consistent likeness. A repeated seed alone won’t establish identity across scenes.
