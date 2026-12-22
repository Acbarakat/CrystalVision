-- Vincent (Death Penalty): Vincent cannot be broken by opposing Summons or
-- abilities that don't deal damage ("break" effects; a break caused by their
-- damage still happens). Death Penalty 《S》《5》《Dull》: Choose as many
-- Forwards as you want with a total cost of 7 or less. Break them.
return {
    effect_protection = { { effect = "break", kind = "any", opponent = true } },
    activated = {
        cp_cost = { "any", "any", "any", "any", "any" },
        dull_source = true,
        special_discard = true,
        on_resolve = function(ctx)
            local targets = ctx:choose_targets({ kind = "Forward", count = 99, up_to = true, max_total_cost = 7 })
            for _, target in ipairs(targets) do
                target:destroy()
            end
        end,
    },
}
