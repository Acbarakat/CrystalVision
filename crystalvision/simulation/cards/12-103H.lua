-- Beatrix (12-103H): When Beatrix or a [Job (Knight)] enters your field, all
-- the Forwards you control gain +2000 power until the end of the turn.
-- 《0》: During this turn, the cost required to cast your next [Job (Knight)]
-- Forward is reduced by 2 (it cannot become 0). You can only use this ability
-- during your turn and only once per turn.
-- BLOCKED (not scripted): "《0》: During this turn, the cost required to cast
-- your next [Job (Knight)] Forward is reduced by 2 ..." (needs a turn-scoped
-- cost reduction)
return {
    character_enter_filter = { scope = "mine", any_of = { { name = "Beatrix" }, { job = "Knight" } } },
    on_character_enter = function(ctx)
        for _, forward in ipairs(ctx:all_matching({ kind = "Forward", scope = "mine", snapshot = true })) do
            forward:gain_power(2000)
        end
    end,
}
