-- Lasswell (16-042R): When Lasswell or a [Job (Knight)] enters your field,
-- choose 1 Character. Dull it and Freeze it.
-- At the end of each of your turns, if a [Job (Knight)] you controlled
-- attacked this turn, your opponent discards 1 card from their hand.
-- BLOCKED (not scripted): "At the end of each of your turns, if a [Job
-- (Knight)] you controlled attacked this turn, ..." (needs an end-of-turn
-- trigger)
return {
    character_enter_filter = { scope = "mine", any_of = { { name = "Lasswell" }, { job = "Knight" } } },
    on_character_enter = function(ctx)
        local target = ctx:choose_target({ kind = "Character" })
        if target then
            target:dull()
            target:freeze()
        end
    end,
}
