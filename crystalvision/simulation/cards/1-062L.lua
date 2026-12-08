-- Valefor (Summon): Return all Forwards to their owners' hands.
return {
    on_play = function(ctx)
        for _, forward in ipairs(ctx:forwards("all")) do
            forward:return_to_hand()
        end
    end,
}
