-- Refia (19-102L): At the beginning of the Attack Phase during each of your
-- turns, activate all the [Job (Warrior of Light)] you control. When 4 or more
-- dull Characters are activated by this effect, draw 1 card.
-- Dull 4 active [Job (Warrior of Light)]: Choose 1 Forward opponent controls.
-- Put it at the top or bottom of its owner's deck. You can only use this
-- ability once per turn.
-- BLOCKED (not scripted): "Dull 4 active [Job (Warrior of Light)] Characters:
-- ..." (needs a "dull N characters" activation cost)
return {
    on_attack_phase_start = function(ctx)
        if not ctx:is_my_turn() then return end
        local woken = 0
        for _, member in ipairs(ctx:all_matching({ scope = "mine", job = "Warrior of Light", dull = true })) do
            member:activate()
            woken = woken + 1
        end
        if woken >= 4 then ctx:draw(1) end
    end,
}
