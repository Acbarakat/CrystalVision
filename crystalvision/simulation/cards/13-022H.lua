-- Cid Randell (13-022H): If you control a [Card Name (Remedi)], Cid Randell
-- gains +2000 power.
-- Opposing Forwards entering the field will not trigger any auto-abilities
-- (this applies to their own abilities and abilities triggered by your
-- opponent's Forward entering their field).
-- BLOCKED (not scripted): "Opposing Forwards entering the field will not
-- trigger any auto-abilities" (needs a trigger-suppression rule)
return {
    power_grants = { { amount = 2000, scale = "self", control_name = "Remedi" } },
}
