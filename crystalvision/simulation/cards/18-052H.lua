-- Ahriman (18-052H): When Ahriman enters the field, choose 1 Forward other
-- than Multi-Element. Break it.
-- 《0》: Until the end of the turn, Ahriman also becomes a Forward with 8000
-- power. You can only use this ability if you control a Forward of power 9000
-- or more and only once per turn.
-- BLOCKED (not scripted): "When Ahriman enters the field, choose 1 Forward
-- other than Multi-Element. Break it." (needs a multi-element spec key)
return {
    activated = {
        once_per_turn = true,
        condition = function(ctx)
            for _, forward in ipairs(ctx:all_matching({ kind = "Forward", scope = "mine" })) do
                if forward:power() >= 9000 then return true end
            end
            return false
        end,
        on_resolve = function(ctx) ctx:source():becomes_forward(8000, "end_of_turn") end,
    },
}
