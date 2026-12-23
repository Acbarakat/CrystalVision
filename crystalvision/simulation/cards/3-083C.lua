-- Segwarides (3-083C): The [Card Name (Brandelis)] you control gains First
-- Strike during your turn.
-- 《ダル》: Choose 1 Forward. It loses First Strike until the end of the turn.
return {
    static_grants = { { keyword = "First Strike", card_name = "Brandelis", condition = { turn = "mine" } } },
    activated = {
        dull_source = true,
        on_resolve = function(ctx)
            local target = ctx:choose_target({ kind = "Forward" })
            if target then target:remove_keyword("First Strike") end
        end,
    },
}
