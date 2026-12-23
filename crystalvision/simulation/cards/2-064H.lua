-- Barbariccia: Maelstrom 《S》《Wind》《Wind》《Dull》: Deal each Forward opponent
-- controls damage equal to its power minus 1000.
return {
    activated = {
        cp_cost = { "Wind", "Wind" },
        dull_source = true,
        special_discard = true,
        on_resolve = function(ctx)
            local targets = ctx:all_matching({ kind = "Forward", scope = "opponent" })
            local amounts = {}
            for index, target in ipairs(targets) do
                amounts[index] = target:power() - 1000
            end
            for index, target in ipairs(targets) do
                target:deal_damage(amounts[index])
            end
        end,
    },
}
