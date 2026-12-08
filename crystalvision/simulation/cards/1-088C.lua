-- Archer: 《Wind》《Wind》《Dull》, put Archer into the Break Zone:
-- Choose 1 Backup of cost 3 or less. Break it.
return {
    activated = {
        cp_cost = { "Wind", "Wind" },
        dull_source = true,
        discard_source = true,
        on_resolve = function(ctx)
            local target = ctx:choose_target({ kind = "Backup", max_cost = 3 })
            if target then target:destroy() end
        end,
    },
}
