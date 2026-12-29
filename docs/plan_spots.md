# Plan, step 2: from the right area to the exact spot

Written 2026-12-28; Alex said go the same day. What was done is at the end. It follows `docs/plan_names.md`, where names on their own didn't improve the map.

## The idea

The map says roughly where a photo was taken. This step runs afterwards and doesn't change the map. It looks up the names in the photo and suggests the exact spot, but **only when it has good reason to trust it**. Otherwise it says that it can't tell. This is Alex's idea of a McDonald's, the building across the street and the road layout.

A spot counts as right if it is within 300 m of the photo's position. The name on a sign may be across a square, and Flickr positions are only roughly exact.

## What we already know

From the 4,000 everyday practice photos already read (counted on 2026-12-28; small numbers, and the rules were partly made on half of these photos):

| | Photos | Right within 300 m |
|---|---|---|
| Two or more names that are in the list | 44 | |
| Of these, two names within 300 m of each other somewhere in the world | 11 | in 7, one of the agreeing spots is right; in only 3 are all of them right |
| True area known (25 km), and exactly one listed spot in it | 36 | 15 |

- **Two names that agree are a strong hint**, even without knowing the area. With the area known, most of the wrong ones should drop out, but that isn't measured.
- **One name isn't enough on its own**, even in the right area: 15 of 36.
- **It will be rare.** On streets with many shops (938 of the photos), 7% show a listed name and 1.4% show two. So the test needs thousands of shop-street photos.

## The photos

**From the Flickr archive we already use, on streets with at least 10 listed places in a patch of about 100 m.** Never seen by any of our models, and by nobody in our training, practice or Im2GPS3k photos: 233,935 photos by 6,964 people, of whom 5,244 took one in the US. At most two photos per person, at least 1 km apart.

- About 5,000 **practice** photos for all choices, and about 5,000 **test** photos by other people, read only if the practice half passes. A fixed hash decides who is in which half.
- Download: about 1 to 1.5 GB in all, from the archive's public copy on Amazon (`multimedia-commons`), to M:. Faces are blurred before anything is saved, as before. Licences are CC BY and CC BY-SA.
- **Weak points:** at most 500 pixels wide, from 2004 to 2014, and mostly from the US and six other countries. Small signs can't be read, and some shops have closed since.

**Considered: Mapillary.** Its street photos can be 2,048 pixels wide and newer, so more signs would be readable. It needs an access token, so Alex would have to sign up. We couldn't confirm the licence of its photos either. It is the better second test if this one shows promise.

## How it works

1. **Find writing** with the fast text finder (about 0.2 s a photo), and read only photos that have some. First we check on the old practice photos how many usable names this would lose.
2. **Read, check and sort the names** exactly as in version 2 of `plan_names.md`.
3. **List the spots** and score each one: how likely the map finds the area, how rare the name is, and above all how many *different* names stand within 300 m of each other. A long name and a part of it count as one, and so do two signs of the same business.
4. **Decide whether to show it.** A simple rule, set on the practice half, gives each best spot a chance of being right. Below 80% nothing is shown.
5. **Road layout, only if it is needed.** If two or more spots are often left over, the model answers a few questions that a map can check: is there a junction, a railway, a tram line, water, a square? These are compared with the roads around each spot.

**Which map gives the area?** GeoCLIP and PLONK learned from this archive, so today's full map would look too good here. The test uses our own everyday model's map, which never saw these people. The real map knows more, so real use should do somewhat better. It is also reported with the true area given.

## The steps, and when to stop

| Step | What | Goes on if |
|---|---|---|
| A. Text finder | The 4,000 old practice photos | it keeps at least 95% of the photos with a usable name; otherwise every photo is read |
| B. Single and agreeing names | Practice half: one part of the people to set the rule, the other to confirm | in the confirming part, at least 80% of the shown spots are right |
| C. Road layout, cheap look | 50 practice photos with several spots left, answered by eye by Claude without seeing the true spot | it picks the right one clearly more often than the scores alone; otherwise it is dropped |
| D. Test half, once | About 5,000 new photos | at least 30 spots are shown, at least 80% are right, and the low end of the 95% range is above 60% |
| E. Show it in the demo on this PC | | Alex's word |

- **My guess:** 25 to 60 of the 5,000 test photos will get a spot, so D could miss simply because there are too few. That would be reported as "too few", not as "wrong".
- Reported next to it: how many photos get a spot, how many had the right spot in the list but weren't shown, and what the nearest wrong ones were.
- No road or everyday tune, test or sealed photo is used.

## Road data, only if C is reached

| Source | Download | Note |
|---|---|---|
| OpenStreetMap, US (Geofabrik) | 11.5 GB | Roads, railways, water and buildings; licence ODbL. M: has 460 GB free |
| A few states instead | California 1.3 GB, Texas 0.7 GB, New York 0.5 GB | The same |

Whole states or the whole country, never small areas around a spot: asking a server for the streets around one spot would tell it where a photo was taken.

## Time on this PC

About 4 to 5 hours of reading on the graphics card for each half, if the text finder works as hoped, and up to twice that if it doesn't. It can run overnight, and can be stopped and resumed. Building the scripts and the rule comes on top.

## Privacy

This step names exact places, so it matters more here than anywhere else in the project.

- Names are only looked up on this PC, and nothing about a photo is sent out.
- Exact spots are shown only on this PC. A public demo keeps to areas unless Alex decides otherwise.
- Photos, names and spots of single photos are never committed; only sums are.

## Assumptions

- 300 m is close enough to count as the exact spot.
- Being right 80% of the time is the least at which a spot should be shown. A higher mark would show fewer spots.
- US first is fine, as the photos lean that way.

# What was done

**Photos (2026-12-28, `scripts/fetch_spots.py`).** Choosing gave 4,670 practice photos by 3,399 people and 4,887 test photos by 3,565 others, 76% of them from the US. 4,632 practice photos were left after dropping broken and tiny ones.

**A misses (`scripts/find_text.py`).** The text finder kept 142 of the 157 old practice photos with a listed name: 90%, and the mark is 95%. So every photo is read.

**The rule, fixed before any new photo's result was seen** (`src/astrolabe/spots.py`, `scripts/judge_spots.py`):

1. Every listed place or sight with one of the names is a possible spot. Towns aren't. Names at up to 100,000 places take part, so a big chain can help when another name agrees. Single everyday words stay out.
2. A spot's score is the map's share for its hexagon divided by the places listed there, times how rare the name is. Every *different* name within 300 m multiplies it. A name inside a longer one, or two names on the same listed place, count once.
3. The score becomes a share among all spots and "none of them". Three numbers go into it (how often a read name is listed nearby 0.4, places on a shop street 30, one place added to each count). They were set by reasoning; five other combinations on the old photos gave nearly the same order.
4. A curve with two numbers turns the share into a chance of being right. It is fitted on the old practice photos and the new photos of half the practice people, and confirmed on the other half. A spot is shown from a chance of 80%.

On the old photos, 13 of the 20 highest shares are right. These photos were looked at while the rule was written.

**B misses (2026-12-29, `results/spots_rule.json`), so the work stops here.** In the confirming half of the people, 8 of 2,342 photos got a spot and 4 of the 8 were right within 300 m. The mark is 80%. With so few, the true share could be anywhere from about 13% to 88%.

| | Old photos and first half (rule set here) | Second half (confirms) |
|---|---|---|
| Photos | 6,290 | 2,342 |
| With a listed name | 408 | 224 |
| Right spot somewhere in the list | 153 | 94 |
| Best spot right, shown or not | 64 | 39 |
| Shown | 8 | 8 |
| Of these, right | 7 | 4 |

The four wrong ones:

- **One near miss:** 307 m off, just over the line.
- **One big place:** two names that agree, in the right part of the city, but 1.4 km off.
- **A kind of business read as a name**, twice ("wine tasting", "urgent care"): the spot was 90 km and 2.8 km off. Such words stand beside many shops, so they agree by chance.

Counting the near miss as right would give 5 of 8, which still misses.

**Too few either way.** At this rate the test half would show about 17 spots, and step D needs 30. So a better rule alone wouldn't be enough; more photos would need a readable, listed name.

Not done: C (road layout), D and E. No road data was downloaded. The test photos (`spots_test`) are unread and can still be used once. The practice results have now been seen, so a second version would need new practice people to confirm it.
