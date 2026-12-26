-- Shantotto (4-083L): Colossal Shantotto 《S》《土》《土》《土》《ダル》: Deal 5000
-- damage to all the Forwards.
-- BLOCKED (not scripted): When Shantotto is dealt damage, deal the same amount
-- of damage to all the Forwards other than Shantotto. If a Forward damaged by
-- this ability is put into the Break Zone this turn, remove it from the game
-- instead. The engine has no "Forward is dealt damage" trigger.
return {
    activated = {
        cp_cost = { "Earth", "Earth", "Earth" },
        dull_source = true,
        special_discard = true,
        on_resolve = function(ctx)
            for _, forward in ipairs(ctx:all_matching({ kind = "Forward" })) do
                forward:deal_damage(5000)
            end
        end,
    },
}
