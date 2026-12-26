-- Byblos (16-038H): When your opponent discards 1 or more cards from their
-- hand due to your Summons or abilities, choose 1 Forward opponent controls.
-- Dull it and Freeze it.
-- Damage 3 -- 《0》: Until the end of the turn, Byblos also becomes a Forward
-- with 7000 power and "When Byblos attacks, your opponent discards 1 card from
-- their hand." You can only use this ability once per turn.
-- BLOCKED (not scripted): "When your opponent discards 1 or more cards from
-- their hand due to your Summons or abilities, ..." (needs a discard event)
local function discard(ctx) ctx:discard_from_hand("opponent", 1) end
return {
    activated = {
        min_controller_damage = 3,
        once_per_turn = true,
        on_resolve = function(ctx)
            local byblos = ctx:source()
            byblos:becomes_forward(7000, "end_of_turn")
            byblos:grant_trigger("attack", discard)
        end,
    },
}
