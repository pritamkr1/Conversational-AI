# Edge Cases Handled in Resonance App

## Silent/Empty Audio Detection

### **Client-Side (Browser)**
1. **Blob size check** - Recorded audio < 1KB is rejected
   - Message: "no speech detected (too quiet or too short)"
   
2. **Converted WAV size check** - After webm→wav conversion, if < 1KB
   - Message: "no speech detected (silent recording)"
   
3. **Empty chunks** - If no audio data was recorded at all
   - Message: "nothing recorded"

### **Server-Side (Backend)**

#### Audio Validation (`server.py`)
- **Minimum duration**: Audio < 0.2 seconds (3200 samples at 16kHz) rejected
- **Energy check**: Very quiet audio (energy < 0.01) rejected
  - Message: "audio too quiet - no speech detected"

#### STT/Pipeline Validation (`pipeline/__init__.py`)
- **Empty transcript**: If Whisper returns no text
  - Message: "No speech detected - please speak clearly"
  
#### Error Handling
- All errors wrapped in try-catch
- ValueError exceptions caught and returned to client
- General exceptions logged and returned as 500 error

---

## User Experience for Silent Recording

### What User Sees

**Scenario: Hold orb, say nothing, release**

1. ✅ Client checks blob size → Rejects if too small
2. ✅ Shows: **"no speech detected (too quiet or too short)"**
3. ✅ Status reverts to: "tap & hold the orb to talk"
4. ✅ User can try again

**Scenario: Whisper detects silence**

If by chance empty blob passes size check:

1. Server checks energy level
2. If too quiet: **"audio too quiet - no speech detected"**
3. Shown in UI status
4. No LLM call made

**Scenario: Whisper recognizes no words**

If audio has some noise but no actual speech:

1. Whisper transcribe returns empty string
2. Pipeline catches this
3. **"No speech detected - please speak clearly"**
4. Error shown to user

---

## Thresholds

| Check | Threshold | Rationale |
|-------|-----------|-----------|
| Blob size (pre-conversion) | 1 KB | Header overhead only, no content |
| WAV size (post-conversion) | 1 KB | 44-byte header + minimal audio data |
| Audio duration | 0.2 sec (3200@16kHz) | Too fast to be real speech |
| Audio energy | 0.01 | Very faint/background only |

---

## Testing

To test silent handling:

1. Open app at http://localhost:5000
2. Hold the orb for 1-2 seconds without speaking
3. Release
4. Should see error message
5. Try again with actual speech

---

## Future Improvements

- [ ] Adjustable silence thresholds (user preference)
- [ ] Audio level indicator during recording (real-time feedback)
- [ ] "Too quiet" hint with volume visual
- [ ] Retry counter (suggest speaking louder after 2 silent attempts)
- [ ] Recording timeout (auto-stop after 30 sec)
