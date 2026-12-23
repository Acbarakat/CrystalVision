-- Jack (3-111H): Jack cannot block. (printed restriction, read from the
-- card text; lost with Jack's abilities)
-- When Jack attacks, Jack does not activate during your next Active Phase.
-- Reflex 《S》《雷》: Activate Jack. Jack loses all his abilities until the end
-- of the turn.
return {
    on_attack = function(ctx)
        ctx:source():skip_next_activation()
    end,
    activated = {
        cp_cost = { "Lightning" },
        special_discard = true,
        on_resolve = function(ctx)
            local source = ctx:source()
            source:activate()
            -- The delayed "does not activate" stays (Game Research ruling).
            source:suppress_abilities()
        end,
    },
}
