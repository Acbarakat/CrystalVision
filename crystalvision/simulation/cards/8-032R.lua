-- Shiva (8-032R): You can only cast Shiva during your turn.
-- Choose up to 3 Forwards or Monsters opponent controls. Dull them and Freeze
-- them.
-- BLOCKED (not scripted): the casting restriction (needs a script key the
-- legal-action check reads). Until then it has no effect on the opponent's
-- turn.
return {
    on_play = function(ctx)
        if not ctx:is_my_turn() then return end
        local targets = ctx:choose_targets({
            scope = "opponent", count = 3, up_to = true,
            any_of = { { kind = "Forward" }, { kind = "Monster" } },
        })
        for _, target in ipairs(targets) do
            target:dull()
            target:freeze()
        end
    end,
}
