-- Atomos (16-043H): During each turn, when you cast the second card you've
-- cast, choose up to 2 Backups. Activate them.
-- Damage 3 -- 《0》: Until the end of the turn, Atomos also becomes a Forward
-- with 7000 power and "When Atomos attacks, activate all the Backups you
-- control." You can only use this ability once per turn.
-- BLOCKED (not scripted): "During each turn, when you cast the second card
-- you've cast, ..." (needs a cast event and count for every card type)
local function wake(ctx) ctx:activate_backups() end
return {
    activated = {
        min_controller_damage = 3,
        once_per_turn = true,
        on_resolve = function(ctx)
            local atomos = ctx:source()
            atomos:becomes_forward(7000, "end_of_turn")
            atomos:grant_trigger("attack", wake)
        end,
    },
}
