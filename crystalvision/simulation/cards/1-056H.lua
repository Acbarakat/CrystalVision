-- Josef (II): Brave. 《Dull》, put Josef into the Break Zone: Choose 1 blocking
-- Forward. It cannot be broken this turn. No printed timing limit: it needs
-- a blocking Forward still on the field (Block Response / Damage Resolution).
return {
    keywords = { "Brave" },
    activated = {
        dull_source = true,
        discard_source = true,
        window = "block_response",
        condition = function(ctx) return ctx:has_blocker() end,
        on_resolve = function(ctx)
            local target = ctx:blocking_forward()
            if target then target:prevent_break() end
        end,
    },
}
