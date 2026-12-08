-- Snow: blocking dulls a Forward; Vendetta may only be used while Snow is
-- blocking and grants +2000 power and First Strike until end of turn.
return {
    on_block = function(ctx)
        local target = ctx:choose_forward()
        if target then target:dull() end
    end,
    activated = { cp_cost = { "Ice" }, special_discard = true,
        window = "block_response",
        condition = function(ctx) return ctx:source_is_blocker() end,
        on_resolve = function(ctx)
            local source = ctx:source()
            source:gain_power(2000)
            source:grant_keyword("First Strike")
        end },
}
