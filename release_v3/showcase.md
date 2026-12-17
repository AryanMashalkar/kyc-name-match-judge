| Set | Name A | Name B | True label | Classical fuzzy | Untrained 4B (few-shot) | Tuned v3 |
|---|---|---|---|---|---|---|
| cross_script | बसवराज साराभाई | Basavaraj Sarabhai | SAME / SCRIPT_VARIANT | ❌ DIFFERENT | ✅ SAME / SCRIPT_VARIANT | ✅ SAME / SCRIPT_VARIANT |
| cross_script | सविता व्यास | Savita Sarabhai | NEEDS_PROOF / SURNAME_MISMATCH | ❌ DIFFERENT | ❌ DIFFERENT / GIVEN_NAME_MISMATCH | ✅ NEEDS_PROOF / SURNAME_MISMATCH |
| cross_script | श्री. बोमन व्यास | Boman Vyas | SAME / HONORIFIC | ❌ DIFFERENT | ✅ SAME / SCRIPT_VARIANT | ✅ SAME / HONORIFIC |
| cross_script | मंजुनाथ रतन सैनी | T Ratan Saini | DIFFERENT / INITIAL_CONFLICT | ✅ DIFFERENT | ❌ NEEDS_PROOF / INITIALS | ✅ DIFFERENT / INITIAL_CONFLICT |
| test_v2 | Amit Lal Joshi | amit l. joshi | NEEDS_PROOF / INITIALS | ❌ SAME | ❌ SAME / SPELLING_VARIANT | ✅ NEEDS_PROOF / INITIALS |
| test_v2 | Lakshmi G. Sharma | Lakshmi Baburao Sharma | DIFFERENT / INITIAL_CONFLICT | ❌ NEEDS_PROOF | ❌ NEEDS_PROOF / MISSING_PART | ✅ DIFFERENT / INITIAL_CONFLICT |
| test_v1 | Seema Lal Reddy | REEMA LAL REDDY | DIFFERENT / GIVEN_NAME_MISMATCH | ❌ SAME | ❌ SAME / SPELLING_VARIANT | ✅ DIFFERENT / GIVEN_NAME_MISMATCH |
| test_v2 | Sumit Kumar Tewari | Sumit Kumar Tiwari | SAME / SPELLING_VARIANT | ✅ SAME | ❌ DIFFERENT / MIDDLE_NAME_MISMATCH | ✅ SAME / SPELLING_VARIANT |
| test_v2 | तिवारी संगीता कुमार | Sangeeta Kumar Tiwari | SAME / REORDERED | ❌ DIFFERENT | ❌ DIFFERENT / SCRIPT_VARIANT | ✅ SAME / REORDERED |
| test_v1 | Amit Kumar Kamble | Amit Baburao Kamble | DIFFERENT / MIDDLE_NAME_MISMATCH | ✅ DIFFERENT | ❌ SAME / SPELLING_VARIANT | ✅ DIFFERENT / MIDDLE_NAME_MISMATCH |
| test_v2 | Tushar Baburao Shah | Tushar Baburao Sharma | NEEDS_PROOF / SURNAME_MISMATCH | ❌ SAME | ❌ DIFFERENT / SURNAME_MISMATCH | ❌ SAME / SPELLING_VARIANT |
| cross_script | VARUN KRISHAN SOLANKI | तरुण कृष्ण सोलंकी | DIFFERENT / GIVEN_NAME_MISMATCH | ✅ DIFFERENT | ❌ SAME / SCRIPT_VARIANT | ❌ SAME / SCRIPT_VARIANT |
