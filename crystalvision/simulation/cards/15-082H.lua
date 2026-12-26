-- Hecatoncheir (15-082H): You can only cast Hecatoncheir during your turn.
-- Deal 8000 damage to all Forwards.
-- BLOCKED (not scripted): the casting restriction (needs a script key the
-- legal-action check reads). Until then it has no effect on the opponent's
-- turn.
return {
    on_play = function(ctx)
        if not ctx:is_my_turn() then return end
        for _, forward in ipairs(ctx:all_matching({ kind = "Forward" })) do
            forward:deal_damage(8000)
        end
    end,
}
